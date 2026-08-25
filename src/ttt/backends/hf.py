"""The real backend: a Hugging Face causal LM on one A40.

Scoring uses a **single forward pass per prompt**. Every verbalizer in this
project's templates encodes to exactly one token under both Qwen tokenizers
(verified in `tests/test_hf_contract.py`), so the next-token distribution at the
final prompt position contains every label score at once. That is not a micro-
optimization: it makes the cost of the frozen arm exactly one forward pass,
which is the denominator of every overhead ratio the project reports.

It also removes verbalizer length bias entirely — with one token per label,
`Scoring.SUM` and `Scoring.MEAN` are the same number — so the only normalization
that remains meaningful is contextual calibration.
"""

from __future__ import annotations

import hashlib
from typing import Sequence

from ..ledger import CallLedger
from ..tasks import Prompt
from .base import LabelScores, ModelHost
from .paths import resolve

DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B"


def _pick_dtype(torch, requested: str, device: str) -> str:
    """Choose the widest dtype the device actually supports.

    The `gpu` partition on this cluster is not homogeneous, which cost a smoke
    run to discover: only `nedc_012` carries A40s. The other four nodes are
    GTX 980 Ti (sm_52), GTX 1070 (sm_61), an old Tesla, and RTX 2080 (sm_75) —
    none of which support bfloat16, and asking for it there does not degrade
    gracefully. It fails deep inside cuBLAS with CUBLAS_STATUS_NOT_SUPPORTED,
    several frames below anything that mentions dtype.

    Jobs request `--gres=gpu:a40:1` so this should not fire, but a benchmark
    that dies twenty minutes in because it landed on the wrong card is worse
    than one that picks a supported dtype and says so in the log.
    """
    if requested != "auto":
        return requested
    if device == "cpu" or not torch.cuda.is_available():
        return "float32"
    if torch.cuda.is_bf16_supported():
        return "bfloat16"
    if torch.cuda.get_device_capability()[0] >= 7:
        return "float16"
    return "float32"


class HFHost(ModelHost):
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        device: str = "cuda",
        dtype: str = "auto",
        batch_size: int = 16,
        max_length: int = 2048,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        # Pinned so that "the weights came back" is a statement about bytes.
        # With TF32 on, a restored model is numerically close but not bit-equal,
        # which would hide a genuine leak inside the numerical noise.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

        resolved_dtype = _pick_dtype(torch, dtype, device)
        path = resolve(model_id)
        self.name = model_id
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self._torch = torch

        self.tok = AutoTokenizer.from_pretrained(path)
        # Left padding puts the real final token at index -1 for every sequence
        # in the batch, so one gather at position -1 is correct for all of them.
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        self.dtype = resolved_dtype
        self.model = AutoModelForCausalLM.from_pretrained(
            path, dtype=getattr(torch, resolved_dtype), attn_implementation="eager"
        ).to(device)
        self.model.eval()
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self._cont_cache: dict[tuple[str, ...], list[int]] = {}

    # -- scoring ------------------------------------------------------------

    def _cont_ids(self, continuations: tuple[str, ...]) -> list[int]:
        if continuations not in self._cont_cache:
            ids = []
            for c in continuations:
                enc = self.tok(c, add_special_tokens=False).input_ids
                if len(enc) != 1:
                    raise NotImplementedError(
                        f"verbalizer {c!r} is {len(enc)} tokens. The single-token fast "
                        "path is what makes the frozen arm cost exactly one forward "
                        "pass. Either choose a single-token verbalizer or add a "
                        "multi-token scoring path and update the ledger accounting."
                    )
                ids.append(enc[0])
            self._cont_cache[continuations] = ids
        return self._cont_cache[continuations]

    def score(
        self, prompts: Sequence[Prompt], *, ledger: CallLedger, tag: str
    ) -> list[LabelScores]:
        torch = self._torch
        out: list[LabelScores] = []
        for i in range(0, len(prompts), self.batch_size):
            chunk = list(prompts[i : i + self.batch_size])
            enc = self.tok(
                [p.text for p in chunk],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            ).to(self.device)

            with ledger.timed() as t, torch.no_grad():
                logits = self.model(**enc).logits[:, -1, :].float()
                logprobs = torch.log_softmax(logits, dim=-1).cpu()

            real_tokens = int(enc["attention_mask"].sum().item())
            ledger.forward(
                tag=tag,
                model=self.name,
                n_params=self.n_params,
                # Real tokens, not padded ones. Padding is an artefact of how
                # this implementation batches, and charging it would make the
                # frozen baseline look more expensive on exactly the cells where
                # corruption widens the length spread.
                tokens=real_tokens,
                wall_s=t[0],
                batch=len(chunk),
                padded_tokens=int(enc["input_ids"].numel()),
            )

            per_seq = enc["attention_mask"].sum(dim=1).tolist()
            for j, p in enumerate(chunk):
                ids = self._cont_ids(p.continuations)
                out.append(
                    LabelScores(
                        logprob=tuple(float(logprobs[j, k]) for k in ids),
                        cont_tokens=tuple(1 for _ in ids),
                        prompt_tokens=int(per_seq[j]),
                    )
                )
        return out

    # -- state --------------------------------------------------------------

    def fingerprint(self) -> str:
        h = hashlib.blake2b(digest_size=16)
        for name, p in sorted(self.model.named_parameters()):
            if p.requires_grad:
                h.update(name.encode())
                h.update(p.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
