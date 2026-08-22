from ttt import tasks as T
from ttt.shift import suite as S


def _item(base="ag_news", shift="none", sev=0):
    return S.cell(base, shift, sev, "val", n=4)[0]


def test_prompt_ends_on_the_answer_cue():
    p = T.build(_item(), T.PromptSpec("ag_news", n_demos=4))
    assert p.text.rstrip().endswith("Topic:")
    assert p.text.count("Topic:") == 5  # four demos plus the query


def test_continuations_carry_the_leading_space():
    """BPE encodes ' World' as one token; 'World' after a space is a rarer one.
    Getting this wrong costs accuracy for reasons unrelated to adaptation."""
    p = T.build(_item(), T.PromptSpec("ag_news"))
    assert all(c.startswith(" ") for c in p.continuations)
    assert p.continuations == (" World", " Sports", " Business", " Technology")


def test_continuations_are_aligned_with_label_indices():
    from ttt.shift.datasets import spec

    p = T.build(_item(), T.PromptSpec("ag_news"))
    assert tuple(c.strip() for c in p.continuations) == spec("ag_news").label_names


def test_demos_are_balanced_and_interleaved():
    ds = T.demos(T.PromptSpec("ag_news", n_demos=8))
    labels = [d.label for d in ds]
    assert labels == [0, 1, 2, 3, 0, 1, 2, 3], labels


def test_demos_come_only_from_dev():
    dev = {it.uid for it in S.clean_items("ag_news", "dev")}
    for n in (2, 4, 8, 16):
        assert {d.uid for d in T.demos(T.PromptSpec("ag_news", n_demos=n))} <= dev


def test_demos_are_identical_across_items_in_a_cell():
    """Resampling demos per item would add variance of the same order as the
    effect, and would unpair the paired frozen/TTT comparison."""
    ps = T.PromptSpec("ag_news", n_demos=4)
    a = T.build(S.cell("ag_news", "leet", 3, "val", n=8)[0], ps).text
    b = T.build(S.cell("ag_news", "leet", 3, "val", n=8)[5], ps).text
    prefix = a[: a.rindex("Article:")]
    assert b.startswith(prefix)


def test_clean_demos_are_not_corrupted_by_default():
    it = _item(shift="homoglyph", sev=4)
    p = T.build(it, T.PromptSpec("ag_news", n_demos=4, demo_shift="clean"))
    head = p.text[: p.text.rindex("Article:")]
    assert "а" not in head  # no Cyrillic 'а' among the demos
    assert p.text[p.text.rindex("Article:"):] != head


def test_matched_demos_do_get_corrupted():
    it = _item(shift="homoglyph", sev=4)
    p = T.build(it, T.PromptSpec("ag_news", n_demos=4, demo_shift="matched"))
    head = p.text[: p.text.rindex("Article:")]
    assert "а" in head


def test_with_demos_is_the_matched_compute_knob():
    ps = T.PromptSpec("ag_news", n_demos=4)
    assert T.build(_item(), ps.with_demos(16)).n_demos == 16


def test_every_base_has_templates_matching_its_labels():
    from ttt.shift.datasets import BASES

    for base, s in BASES.items():
        for t in T.TEMPLATES[base]:
            assert len(t.verbalizers) == len(s.label_names), (base, t.name)


def test_calibration_prompt_has_content_free_input():
    p = T.calibration_prompt(T.PromptSpec("ag_news", n_demos=4))
    tail = p.text[p.text.rindex("Article:"):]
    assert "N/A" in tail and p.text.rstrip().endswith("Topic:")
