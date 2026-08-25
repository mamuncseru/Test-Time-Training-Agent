"""Contracts the real backend depends on, checked without loading a model.

`HFHost.score` runs **one forward pass per prompt** and reads every label score
off the final position. That is only correct while every verbalizer is a single
token, and it is the denominator of every overhead ratio the project reports —
so it is a test, not a comment.

Tokenizer-only, so it runs on the login node in under a second.
"""

import pytest

from ttt import tasks as T
from ttt.backends.paths import is_cached
from ttt.operating_point import MODEL, SCALE_CHECK
from ttt.shift.datasets import BASES

MODELS = [MODEL, SCALE_CHECK]


@pytest.mark.parametrize("model_id", MODELS)
def test_every_verbalizer_is_one_token(model_id):
    if not is_cached(model_id):
        pytest.skip(f"{model_id} not in the local HF cache")
    from transformers import AutoTokenizer

    from ttt.backends.paths import resolve

    tok = AutoTokenizer.from_pretrained(resolve(model_id))
    for base in BASES:
        for tpl in T.TEMPLATES[base]:
            for v in tpl.verbalizers:
                ids = tok(" " + v, add_special_tokens=False).input_ids
                assert len(ids) == 1, f"{model_id} {base}/{tpl.name}: {v!r} -> {len(ids)} tokens"


@pytest.mark.parametrize("model_id", MODELS)
def test_verbalizers_are_distinct_tokens(model_id):
    """Two labels sharing a token id would make them unscoreable apart, and the
    confusion would look like a model that cannot tell them apart."""
    if not is_cached(model_id):
        pytest.skip(f"{model_id} not in the local HF cache")
    from transformers import AutoTokenizer

    from ttt.backends.paths import resolve

    tok = AutoTokenizer.from_pretrained(resolve(model_id))
    for base in BASES:
        for tpl in T.TEMPLATES[base]:
            ids = [tok(" " + v, add_special_tokens=False).input_ids[0] for v in tpl.verbalizers]
            assert len(set(ids)) == len(ids), f"{model_id} {base}/{tpl.name}: duplicate token ids"


def test_operating_point_cells_are_real():
    from ttt.operating_point import COLLAPSED, CONTROLS, HEADROOM
    from ttt.shift import corruptions as C

    for group in (HEADROOM, CONTROLS, COLLAPSED):
        for base, shift, sev in group:
            assert base in BASES
            C.get(shift)  # raises if the corruption was renamed
            assert sev in C.SEVERITIES


def test_operating_point_groups_are_disjoint():
    from ttt.operating_point import COLLAPSED, CONTROLS, HEADROOM

    assert not (set(HEADROOM) & set(CONTROLS))
    assert not (set(HEADROOM) & set(COLLAPSED))
    assert not (set(CONTROLS) & set(COLLAPSED))


def test_headroom_cells_have_headroom():
    """The selection criteria, re-asserted against the recorded frozen numbers
    so a later edit to HEADROOM cannot quietly smuggle in a collapsed cell."""
    from ttt.operating_point import CHANCE, CLEAN_ACC, HEADROOM

    for base, _, _ in HEADROOM:
        assert CLEAN_ACC[base] - 0.15 > CHANCE[base] + 0.10, base
