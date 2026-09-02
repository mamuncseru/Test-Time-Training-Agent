"""The `ModelHost` interface — everything the harness is allowed to ask a model.

Scoring lands in Phase 0b; adaptation and revert land in Phase 1. The interface
is declared whole here so the probe is written against the same surface the
benchmark will use, rather than against a throwaway one.

The contract that matters: a host **never** reports its own compute. It is
handed a `CallLedger` and charges every pass to it, tagged by the arm that
asked. `LabelScores` therefore carries no timing or cost field at all — if it
did, two sources of truth would exist and they would drift.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Sequence

from ..adapt.config import AdaptBatch, AdaptConfig, AdaptTrace
from ..ledger import CallLedger
from ..tasks import Prompt


@dataclass(frozen=True)
class LabelScores:
    """Raw per-label log-probabilities for one item.

    Deliberately raw: no argmax, no normalization, no calibration. Those are
    decisions made in analysis, so that one expensive run supports every choice
    instead of freezing the first one that was tried.
    """

    logprob: tuple[float, ...]  # index i is label i
    cont_tokens: tuple[int, ...]  # tokens per verbalizer, for length correction
    prompt_tokens: int

    @property
    def pred(self) -> int:
        return max(range(len(self.logprob)), key=self.logprob.__getitem__)

    @property
    def entropy(self) -> float:
        """Entropy of the normalized label distribution, in nats.

        The fingerprint of the characteristic test-time-training failure:
        entropy minimization collapses the model onto one class and it becomes
        confident and wrong. Accuracy alone cannot distinguish that from a real
        gain; entropy before-and-after can.
        """
        import math

        m = max(self.logprob)
        exp = [math.exp(x - m) for x in self.logprob]
        z = sum(exp)
        p = [e / z for e in exp]
        return -sum(x * math.log(x) for x in p if x > 0)


class ModelHost(abc.ABC):
    """A model that can score labels, adapt to a context, and revert exactly."""

    name: str
    n_params: int

    @abc.abstractmethod
    def score(
        self, prompts: Sequence[Prompt], *, ledger: CallLedger, tag: str
    ) -> list[LabelScores]:
        """Score every label continuation for every prompt.

        Charges one forward pass per prompt to `ledger` under `tag`.
        """

    @abc.abstractmethod
    def fingerprint(self) -> str:
        """A hash of the trainable state.

        Checked after every item in the benchmark, not once in a smoke test.
        Anything other than 1.000 revert fidelity invalidates a run, so this
        has to be cheap enough to call constantly.
        """

    # -- adaptation ---------------------------------------------------------

    @abc.abstractmethod
    def attach(self, config: AdaptConfig) -> None:
        """Install the adaptation surface and snapshot its pristine state.

        Called once per run, not once per item. The snapshot taken here is what
        `revert` restores to, so it must be taken before any gradient has
        touched anything.
        """

    @abc.abstractmethod
    def adapt(
        self,
        batches: list[AdaptBatch],
        config: AdaptConfig,
        *,
        ledger: CallLedger,
        tag: str,
    ) -> AdaptTrace:
        """Take `config.steps` gradient steps on `batches`, from the base state.

        Must be self-contained: a fresh optimizer, a scoped RNG, and no
        dependence on how many items ran before. See the revert contract.
        """

    @abc.abstractmethod
    def revert(self) -> None:
        """Restore the pristine state captured by `attach`."""

    @abc.abstractmethod
    def verify_revert(self) -> bool:
        """Exact equality against the pristine snapshot.

        Separate from `fingerprint` on purpose. `fingerprint` is a cheap hash
        for logging; this is the contract check, and it compares tensors rather
        than a digest of them so a hash collision cannot certify a leak.
        """

    def n_trainable(self) -> int:
        """Parameters the optimizer updates. Equals `n_params` for full
        fine-tuning; a fraction of a percent under LoRA. The ledger needs both
        because only one of the three FLOP terms shrinks."""
        return self.n_params
