"""The isolation contract: the adaptation objective may never see the label.

This is the failure that would invalidate every number in the project while
leaving the code looking entirely reasonable, so it is checked structurally
rather than by review.
"""

import dataclasses
import pathlib

import pytest

from ttt.shift import suite as S
from ttt.shift.base import Item, UnlabeledItem

OBJECTIVES = pathlib.Path(__file__).parent.parent / "src" / "ttt" / "adapt" / "objectives"
# The one sanctioned exception: the oracle deliberately reads the label to
# measure the ceiling, is excluded from every headline number, and is the only
# module this test exempts.
EXEMPT = {"oracle.py", "__init__.py"}


def test_unlabeled_item_has_no_label_field():
    """Not 'label is None' — no such field exists, so reading it is an
    AttributeError at the first test rather than a silent zero."""
    fields = {f.name for f in dataclasses.fields(UnlabeledItem)}
    assert "label" not in fields
    assert not hasattr(UnlabeledItem("u", "t", ("a", "b"), "base", "none", 0), "label")


def test_unlabeled_drops_the_label_and_keeps_everything_else():
    it = S.cell("ag_news", "leet", 2, "val", n=1)[0]
    u = it.unlabeled()
    assert isinstance(u, UnlabeledItem)
    assert (u.uid, u.text, u.shift, u.severity) == (it.uid, it.text, it.shift, it.severity)
    assert not hasattr(u, "label")


def test_unlabeled_item_also_hides_the_clean_text():
    """`clean_text` is the pre-corruption original. An objective that could
    read it would be adapting toward the answer's own distribution — a subtler
    leak than the label, and one that would look like a spectacular result."""
    u = S.cell("ag_news", "leet", 2, "val", n=1)[0].unlabeled()
    assert not hasattr(u, "clean_text")


def test_items_are_frozen():
    it = S.cell("ag_news", "none", 0, "val", n=1)[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        it.text = "rewritten"  # type: ignore[misc]


def test_no_objective_module_reads_a_label():
    """Phase 2 lands the objectives; this test is what stops one of them from
    quietly typing `item.label`."""
    if not OBJECTIVES.is_dir():
        pytest.skip("objectives package lands in Phase 2")
    checked = 0
    for path in sorted(OBJECTIVES.glob("*.py")):
        if path.name in EXEMPT:
            continue
        src = path.read_text()
        assert ".label" not in src, f"{path.name} reads a label"
        assert "clean_text" not in src, f"{path.name} reads the clean text"
        checked += 1
    assert checked > 0, "objectives package exists but contains no modules"


def test_item_type_is_what_the_harness_uses_and_unlabeled_is_what_objectives_get():
    it = S.cell("sst2", "case", 1, "val", n=1)[0]
    assert isinstance(it, Item) and hasattr(it, "label")
