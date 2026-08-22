"""The item schema, and the type-level half of the isolation contract.

`Item` carries a label. `UnlabeledItem` does not — not "has it set to None",
but has no such field at all. Adaptation objectives are typed to accept only
the latter, so training on the gold label is a type error rather than a code
review finding.

That distinction is the whole point. An objective that reaches the label is
not test-time training, it is fine-tuning on the test set, and it would produce
a large, clean, entirely meaningless gain.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class UnlabeledItem:
    """Everything an adaptation objective is allowed to see."""

    uid: str
    text: str
    label_names: tuple[str, ...]
    base: str
    shift: str
    severity: int

    @property
    def n_classes(self) -> int:
        return len(self.label_names)


@dataclass(frozen=True)
class Item:
    """An evaluation item. Only the harness and the scorer ever see `label`."""

    uid: str
    text: str
    label: int
    label_names: tuple[str, ...]
    base: str
    shift: str
    severity: int
    clean_text: str  # pre-corruption, for diagnostics and the recovery ceiling

    def unlabeled(self) -> UnlabeledItem:
        return UnlabeledItem(
            uid=self.uid,
            text=self.text,
            label_names=self.label_names,
            base=self.base,
            shift=self.shift,
            severity=self.severity,
        )

    @property
    def cell(self) -> str:
        return f"{self.base}/{self.shift}/s{self.severity}"
