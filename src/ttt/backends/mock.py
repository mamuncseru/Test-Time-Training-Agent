"""A deterministic, torch-free host, so the pipeline runs on CPU with no GPU.

**What this is for, and what it is not for.** The mock exercises *plumbing*:
ledger accounting, the revert contract, trace shape, JSONL round-trips, and the
harness's pairing logic. Its scores are a hash of the prompt text, so its
accuracy is chance and means nothing.

It is deliberately not a calibrated stand-in that "gets 70% right". Building one
would require the mock to see the label, which is precisely the leak the
isolation contract exists to prevent — and a mock that can see labels is exactly
the sort of convenience that ends up wired into a real run. **No number the mock
produces may appear in a report.**
"""

from __future__ import annotations

import hashlib
import math
import struct
from typing import Sequence

from ..adapt.config import AdaptBatch, AdaptConfig, AdaptTrace
from ..ledger import CallLedger
from ..tasks import Prompt
from .base import LabelScores, ModelHost


def _unit_hash(*parts: object) -> float:
    """A stable float in [0, 1) — never `hash()`, which is salted per process."""
    key = "\x00".join(str(p) for p in parts).encode()
    (n,) = struct.unpack(">Q", hashlib.blake2b(key, digest_size=8).digest())
    return n / 2**64


class MockHost(ModelHost):
    def __init__(
        self,
        *,
        name: str = "mock",
        n_params: int = 500_000_000,
        n_trainable_params: int = 1_000_000,
        tokens_per_char: float = 0.25,
        seed: int = 0,
    ) -> None:
        self.name = name
        self.n_params = n_params
        self._n_trainable = n_trainable_params
        self.tokens_per_char = tokens_per_char
        self.seed = seed
        # The "weights": a single number that adaptation perturbs and revert
        # restores. Small, but it exercises the same contract the real host has.
        self._state: float = 0.0
        self._pristine: float = 0.0
        self._config: AdaptConfig | None = None
        self._attached = False

    # -- scoring ------------------------------------------------------------

    def _tokens(self, text: str) -> int:
        return max(1, int(len(text) * self.tokens_per_char))

    def score(
        self, prompts: Sequence[Prompt], *, ledger: CallLedger, tag: str
    ) -> list[LabelScores]:
        out: list[LabelScores] = []
        for p in prompts:
            n_tok = self._tokens(p.text)
            ledger.forward(
                tag=tag, model=self.name, n_params=self.n_params, tokens=n_tok, wall_s=0.0
            )
            raw = [
                _unit_hash(self.seed, p.text, c) + self._state * _unit_hash(c, "drift")
                for c in p.continuations
            ]
            z = math.log(sum(math.exp(r) for r in raw))
            out.append(
                LabelScores(
                    logprob=tuple(r - z for r in raw),
                    cont_tokens=tuple(1 for _ in p.continuations),
                    prompt_tokens=n_tok,
                )
            )
        return out

    # -- adaptation ---------------------------------------------------------

    def attach(self, config: AdaptConfig) -> None:
        self._config = config
        self._pristine = self._state
        self._attached = True

    def adapt(
        self,
        batches: list[AdaptBatch],
        config: AdaptConfig,
        *,
        ledger: CallLedger,
        tag: str,
    ) -> AdaptTrace:
        if not self._attached:
            raise RuntimeError("call attach() before adapt()")
        if not batches:
            return AdaptTrace(abort_reason="no batches")

        trace = AdaptTrace()
        tokens = sum(len(b.input_ids) for b in batches)
        # A plausible decaying loss curve, seeded by the batch content so two
        # different contexts give different traces and the same context repeats.
        base = 2.0 + _unit_hash(self.seed, batches[0].name, tokens)
        for step in range(config.steps):
            ledger.forward(tag=tag, model=self.name, n_params=self.n_params, tokens=tokens)
            ledger.backward(
                tag=tag, model=self.name, n_params=self.n_params,
                n_trainable=self._n_trainable, tokens=tokens,
            )
            ledger.optim(tag=tag, model=self.name, n_trainable=self._n_trainable)
            trace.losses.append(base * math.exp(-0.3 * step))
            trace.grad_norms.append(1.0 * math.exp(-0.2 * step))
            trace.tokens += tokens
            trace.steps_taken += 1
            self._state += config.lr * 100.0
        return trace

    def revert(self) -> None:
        self._state = self._pristine

    def verify_revert(self) -> bool:
        return self._state == self._pristine

    def fingerprint(self) -> str:
        return hashlib.blake2b(
            struct.pack(">d", self._state), digest_size=16
        ).hexdigest()

    def n_trainable(self) -> int:
        return self._n_trainable
