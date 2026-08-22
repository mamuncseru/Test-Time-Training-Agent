"""Split hygiene. Every one of these guards a way a benchmark leaks."""

from collections import Counter

import pytest

from ttt.shift import corruptions as C
from ttt.shift import suite as S
from ttt.shift.datasets import BASES

BASE_LIST = sorted(BASES)


@pytest.mark.parametrize("base", BASE_LIST)
def test_splits_are_disjoint(base):
    sets = {sp: set(S.split_indices(base, sp)) for sp in S.SPLITS}
    for i, a in enumerate(S.SPLITS):
        for b in S.SPLITS[i + 1:]:
            assert not (sets[a] & sets[b]), f"{base}: {a} ∩ {b}"


@pytest.mark.parametrize("base", BASE_LIST)
def test_pool_cannot_be_retrieved_into_test(base):
    """The retrieval objective adapts on `pool`. If `pool` overlapped `test`,
    it would be training on the answers and the gain would be pure leakage."""
    pool = {u.uid for u in S.unlabeled_pool(base, "none", 0)}
    for split in ("dev", "val", "test"):
        assert not (pool & {it.uid for it in S.clean_items(base, split)})


@pytest.mark.parametrize("base", BASE_LIST)
def test_splits_are_stable_across_calls(base):
    assert S.split_indices(base, "test") == S.split_indices(base, "test")


@pytest.mark.parametrize("base", BASE_LIST)
def test_cell_holds_items_fixed_across_severity(base):
    """A severity curve must be measured on one fixed set of documents.

    Redrawing per severity would put sampling noise on the x-axis, and it would
    look exactly like the effect this project is trying to detect.
    """
    ref = [it.uid for it in S.cell(base, "leet", 1, "val", n=16)]
    for shift in ("leet", "homoglyph", "template"):
        for sev in C.SEVERITIES:
            assert [it.uid for it in S.cell(base, shift, sev, "val", n=16)] == ref


@pytest.mark.parametrize("base", BASE_LIST)
def test_cells_are_class_balanced(base):
    n_classes = len(BASES[base].label_names)
    counts = Counter(it.label for it in S.cell(base, "none", 0, "val", n=4 * n_classes))
    assert set(counts) == set(range(n_classes))
    assert max(counts.values()) - min(counts.values()) <= 1


def test_clean_text_survives_corruption():
    it = S.cell("ag_news", "homoglyph", 4, "val", n=1)[0]
    assert it.text != it.clean_text
    assert it.clean_text == S.cell("ag_news", "none", 0, "val", n=1)[0].text
    assert it.cell == "ag_news/homoglyph/s4"


def test_severity_zero_ignores_shift_name():
    a = S.cell("ag_news", "leet", 0, "val", n=8)
    b = S.cell("ag_news", "homoglyph", 0, "val", n=8)
    assert [x.text for x in a] == [x.text for x in b]


def test_all_cells_counts_clean_control_once():
    cells = S.all_cells(bases=["ag_news"])
    assert cells.count(("ag_news", "none", 0)) == 1
    assert not any(sev == 0 for _, sh, sev in cells if sh != "none")
