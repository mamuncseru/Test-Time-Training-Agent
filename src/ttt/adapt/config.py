"""Adaptation configuration, batches, and the trace a run leaves behind.

Kept free of any backend import so `backends/base.py` can depend on it without
a cycle.

`AdaptBatch` is deliberately just token ids plus a loss mask. Every objective in
Phase 2 that is a token-level cross-entropy — causal LM on the test input, span
infilling, leave-one-out over demonstrations, retrieval over the unlabeled pool
— is expressible as "predict these positions, ignore those". Entropy
minimization is not, because its loss lives on the label distribution rather
than on tokens; it gets an explicit escape hatch rather than a mask that
pretends to be one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Which modules LoRA attaches to. Attention and MLP projections both, because
# the shift this project targets is a re-encoding of the input surface and there
# is no prior reason to think it lives in one and not the other.
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass(frozen=True)
class AdaptConfig:
    surface: str = "lora"  # "lora" | "full" | "layernorm"
    lr: float = 1e-4
    steps: int = 5
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0  # zero by default: see the RNG note in hf.py
    lora_targets: tuple[str, ...] = LORA_TARGETS
    weight_decay: float = 0.0
    # Divergence guardrails. `grad_clip` bounds the step; `max_grad_norm_abort`
    # stops the adaptation outright, because a run that has to be clipped every
    # step is not converging, it is being held down.
    grad_clip: float | None = 1.0
    max_grad_norm_abort: float = 1e4
    seed: int = 0

    def tag(self) -> str:
        return f"{self.surface}-r{self.lora_r}-lr{self.lr:g}-s{self.steps}"


@dataclass(frozen=True)
class AdaptBatch:
    """One training example built from the test context.

    `loss_mask[i] == 1` means position `i` is predicted from everything before
    it. The mask is over *targets*, so the shift-by-one against `input_ids` is
    the engine's job, not the objective's — doing it in each objective is how
    an off-by-one gets into one of five objectives and nowhere else.
    """

    input_ids: list[int]
    loss_mask: list[int]
    name: str = ""

    def __post_init__(self) -> None:
        if len(self.input_ids) != len(self.loss_mask):
            raise ValueError(
                f"input_ids ({len(self.input_ids)}) and loss_mask "
                f"({len(self.loss_mask)}) must be the same length"
            )
        if not any(self.loss_mask):
            raise ValueError(f"batch {self.name!r} has an all-zero loss mask")

    @property
    def n_targets(self) -> int:
        return sum(self.loss_mask)


@dataclass
class AdaptTrace:
    """What happened during one item's adaptation.

    Every field here exists because a gain with no trace behind it cannot be
    credited to the objective. If the loss did not fall, whatever moved the
    accuracy was not this.
    """

    losses: list[float] = field(default_factory=list)
    grad_norms: list[float] = field(default_factory=list)
    steps_taken: int = 0
    diverged: bool = False
    abort_reason: str = ""
    tokens: int = 0
    wall_s: float = 0.0

    @property
    def loss_delta(self) -> float:
        """Negative means the objective improved."""
        if len(self.losses) < 2:
            return float("nan")
        return self.losses[-1] - self.losses[0]

    @property
    def max_grad_norm(self) -> float:
        return max(self.grad_norms) if self.grad_norms else float("nan")

    def to_dict(self) -> dict:
        return {
            "losses": self.losses,
            "grad_norms": self.grad_norms,
            "steps_taken": self.steps_taken,
            "diverged": self.diverged,
            "abort_reason": self.abort_reason,
            "tokens": self.tokens,
            "wall_s": self.wall_s,
            "loss_delta": self.loss_delta,
        }
