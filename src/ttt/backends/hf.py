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
import math
from typing import Sequence

from ..adapt.config import AdaptBatch, AdaptConfig, AdaptTrace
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
        self._pristine: dict[str, "object"] = {}
        self._config: AdaptConfig | None = None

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

    # -- adaptation ---------------------------------------------------------

    def attach(self, config: AdaptConfig) -> None:
        """Install the adaptation surface and snapshot its pristine state."""
        torch = self._torch

        if config.surface == "lora":
            from peft import LoraConfig, get_peft_model

            self.model = get_peft_model(
                self.model,
                LoraConfig(
                    r=config.lora_r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    target_modules=list(config.lora_targets),
                    bias="none",
                    task_type="CAUSAL_LM",
                ),
            )
        elif config.surface == "full":
            for p in self.model.parameters():
                p.requires_grad_(True)
        elif config.surface == "layernorm":
            for name, p in self.model.named_parameters():
                p.requires_grad_("norm" in name.lower() or "ln" in name.lower())
        else:
            raise ValueError(f"unknown adaptation surface {config.surface!r}")

        self._config = config
        # The snapshot is taken here, before any gradient exists, and cloned so
        # it cannot alias a tensor the optimizer is about to write through.
        self._pristine = {
            n: p.detach().clone()
            for n, p in self.model.named_parameters()
            if p.requires_grad
        }
        if not self._pristine:
            raise RuntimeError(f"surface {config.surface!r} left nothing trainable")
        self.model.eval()  # no dropout, no batchnorm drift, even while training

    def adapt(
        self,
        batches: list[AdaptBatch],
        config: AdaptConfig,
        *,
        ledger: CallLedger,
        tag: str,
    ) -> AdaptTrace:
        torch = self._torch
        if self._config is None:
            raise RuntimeError("call attach() before adapt()")
        if not batches:
            return AdaptTrace(abort_reason="no batches")

        trace = AdaptTrace()
        n_train = self.n_trainable()
        params = [p for p in self.model.parameters() if p.requires_grad]

        # A fresh optimizer per item. Adam moments carried across items would
        # mean item k is adapted from a warm optimizer, and the benchmark would
        # be measuring an ordering artefact rather than adaptation.
        opt = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)

        # A scoped RNG. Any stochasticity here (dropout, if it is ever enabled)
        # would otherwise advance the global generator, making the *frozen*
        # arm's scores depend on how many TTT items happened to run before it.
        rng_state = torch.get_rng_state()
        cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        )
        torch.manual_seed(config.seed)

        try:
            with ledger.timed() as total_t:
                for step in range(config.steps):
                    opt.zero_grad(set_to_none=True)
                    loss, tokens = self._objective_loss(batches)

                    if not torch.isfinite(loss):
                        trace.diverged = True
                        trace.abort_reason = f"non-finite loss at step {step}"
                        break

                    loss.backward()
                    gn = float(
                        torch.nn.utils.clip_grad_norm_(
                            params,
                            config.grad_clip if config.grad_clip else float("inf"),
                        )
                    )
                    trace.losses.append(float(loss.detach()))
                    trace.grad_norms.append(gn)
                    trace.tokens += tokens

                    ledger.forward(
                        tag=tag, model=self.name, n_params=self.n_params, tokens=tokens
                    )
                    ledger.backward(
                        tag=tag, model=self.name, n_params=self.n_params,
                        n_trainable=n_train, tokens=tokens,
                    )
                    ledger.optim(tag=tag, model=self.name, n_trainable=n_train)

                    if not math.isfinite(gn) or gn > config.max_grad_norm_abort:
                        trace.diverged = True
                        trace.abort_reason = f"grad norm {gn:.3e} at step {step}"
                        break

                    opt.step()
                    trace.steps_taken += 1
            trace.wall_s = total_t[0]
        finally:
            # Restored even if adaptation threw, so one bad item cannot silently
            # shift every later frozen score.
            torch.set_rng_state(rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)

        return trace

    def _objective_loss(self, batches: list[AdaptBatch]):
        """Mean token cross-entropy over the masked positions of every batch.

        Padded into one tensor rather than looped, so `steps` means the same
        number of optimizer updates regardless of how many batches an objective
        produced.
        """
        torch = self._torch
        pad = self.tok.pad_token_id
        width = max(len(b.input_ids) for b in batches)

        ids = torch.full((len(batches), width), pad, dtype=torch.long)
        attn = torch.zeros((len(batches), width), dtype=torch.long)
        mask = torch.zeros((len(batches), width), dtype=torch.long)
        for i, b in enumerate(batches):
            n = len(b.input_ids)
            # Right padding here (scoring uses left) because the loss is gathered
            # by an explicit mask rather than by position -1.
            ids[i, :n] = torch.tensor(b.input_ids, dtype=torch.long)
            attn[i, :n] = 1
            mask[i, :n] = torch.tensor(b.loss_mask, dtype=torch.long)

        ids, attn, mask = ids.to(self.device), attn.to(self.device), mask.to(self.device)
        logits = self.model(input_ids=ids, attention_mask=attn).logits

        # Predict position t from everything before it: targets are shifted left.
        tgt = ids[:, 1:]
        tgt_mask = mask[:, 1:]
        lp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
        picked = lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        n_targets = tgt_mask.sum()
        loss = -(picked * tgt_mask).sum() / n_targets.clamp(min=1)
        return loss, int(attn.sum().item())

    def revert(self) -> None:
        torch = self._torch
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad:
                    p.copy_(self._pristine[n])

    def verify_revert(self) -> bool:
        torch = self._torch
        with torch.no_grad():
            for n, p in self.model.named_parameters():
                if p.requires_grad and not torch.equal(p, self._pristine[n]):
                    return False
        return True

    def frozen_context(self):
        """Score with the adapter disabled, for the paired frozen arm.

        Lets both arms come off one loaded model. It is also a cross-check on
        `revert`: after reverting, LoRA's B matrices are back to zero, so the
        adapter is the identity and scores taken inside this context must match
        scores taken outside it exactly.
        """
        import contextlib

        if hasattr(self.model, "disable_adapter"):
            return self.model.disable_adapter()
        return contextlib.nullcontext()
