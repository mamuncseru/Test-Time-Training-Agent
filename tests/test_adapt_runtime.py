"""The revert contract and the ledger accounting around adaptation.

These run on CPU against the mock. They check the *contract* — that the
interface makes leaks impossible to express — not the numerics, which need a
GPU and live in `bench/verify_runtime.py`.
"""

import pytest

from ttt import tasks as T
from ttt.adapt.config import AdaptBatch, AdaptConfig
from ttt.backends.mock import MockHost
from ttt.ledger import CallLedger
from ttt.shift import suite as S

CFG = AdaptConfig(lr=1e-4, steps=3)


def _batch(name="clm"):
    return AdaptBatch([1, 2, 3, 4, 5], [0, 1, 1, 1, 1], name)


def _prompt():
    it = S.cell("ag_news", "leet", 3, "val", n=1)[0]
    return T.build(it, T.PromptSpec("ag_news", n_demos=0))


def test_adapt_before_attach_is_an_error():
    with pytest.raises(RuntimeError):
        MockHost().adapt([_batch()], CFG, ledger=CallLedger(), tag="ttt.adapt")


def test_revert_restores_state_exactly():
    h = MockHost()
    h.attach(CFG)
    fp = h.fingerprint()
    h.adapt([_batch()], CFG, ledger=CallLedger(), tag="ttt.adapt")
    assert not h.verify_revert()
    h.revert()
    assert h.verify_revert()
    assert h.fingerprint() == fp


def test_scores_are_bit_identical_after_revert():
    """The property the whole benchmark rests on: a reverted model must be the
    same model. Anything less and the frozen arm drifts across the run."""
    h, led, p = MockHost(), CallLedger(), _prompt()
    before = h.score([p], ledger=led, tag="frozen.answer")[0]
    h.attach(CFG)
    for _ in range(5):
        h.adapt([_batch()], CFG, ledger=led, tag="ttt.adapt")
        h.revert()
    after = h.score([p], ledger=led, tag="frozen.answer")[0]
    assert before.logprob == after.logprob


def test_adaptation_actually_changes_the_scores():
    """The negative of the test above. If adaptation cannot move a score, the
    revert test passes vacuously and proves nothing."""
    h, led, p = MockHost(), CallLedger(), _prompt()
    before = h.score([p], ledger=led, tag="frozen.answer")[0]
    h.attach(CFG)
    h.adapt([_batch()], CFG, ledger=led, tag="ttt.adapt")
    assert h.score([p], ledger=led, tag="ttt.answer")[0].logprob != before.logprob


def test_adaptation_is_independent_of_how_many_items_preceded_it():
    """Ordering artefact detector.

    If optimizer moments, RNG state, or anything else survives an item, the
    tenth adaptation differs from the first even on identical input — and the
    benchmark measures position in the queue rather than adaptation.
    """
    h, led = MockHost(), CallLedger()
    h.attach(CFG)
    traces = []
    for _ in range(10):
        traces.append(h.adapt([_batch()], CFG, ledger=led, tag="ttt.adapt").losses)
        h.revert()
    assert all(t == traces[0] for t in traces)


def test_trace_records_a_descending_loss():
    h = MockHost()
    h.attach(CFG)
    tr = h.adapt([_batch()], AdaptConfig(lr=1e-4, steps=4), ledger=CallLedger(), tag="ttt.adapt")
    assert tr.steps_taken == 4
    assert tr.losses == sorted(tr.losses, reverse=True)
    assert tr.loss_delta < 0
    assert not tr.diverged


def test_empty_batches_do_not_silently_adapt():
    h = MockHost()
    h.attach(CFG)
    tr = h.adapt([], CFG, ledger=CallLedger(), tag="ttt.adapt")
    assert tr.steps_taken == 0 and tr.abort_reason == "no batches"


def test_ledger_charges_forward_backward_and_optim_per_step():
    h, led = MockHost(), CallLedger()
    h.attach(CFG)
    h.adapt([_batch()], AdaptConfig(lr=1e-4, steps=3), ledger=led, tag="ttt.adapt")
    assert led.by_kind("forward").entries == 3
    assert led.by_kind("backward").entries == 3
    assert led.by_kind("optim").entries == 3


def test_lora_adaptation_is_charged_about_4nt():
    """The compute contract, end to end through a host rather than in isolation."""
    h, led = MockHost(n_params=500_000_000, n_trainable_params=1_000_000), CallLedger()
    h.attach(CFG)
    tr = h.adapt([_batch()], AdaptConfig(lr=1e-4, steps=1), ledger=led, tag="ttt.adapt")
    ratio = led.tags_with_prefix("ttt").flops / (h.n_params * tr.tokens)
    assert 4.0 < ratio < 4.01, ratio


def test_adapt_and_answer_are_charged_to_separate_tags():
    """So the cost of adaptation can be reported apart from the answer it buys."""
    h, led, p = MockHost(), CallLedger(), _prompt()
    h.attach(CFG)
    h.adapt([_batch()], CFG, ledger=led, tag="ttt.adapt")
    h.score([p], ledger=led, tag="ttt.answer")
    assert led.by_tag("ttt.adapt").flops > 0
    assert led.by_tag("ttt.answer").flops > 0
    assert led.by_kind("backward").tokens == led.by_tag("ttt.adapt").tokens / 2


def test_host_is_deterministic_across_instances():
    led = CallLedger()
    p = _prompt()
    a = MockHost().score([p], ledger=led, tag="t")[0]
    b = MockHost().score([p], ledger=led, tag="t")[0]
    assert a.logprob == b.logprob


def test_config_tag_is_stable_and_descriptive():
    assert AdaptConfig(surface="lora", lora_r=8, lr=1e-4, steps=5).tag() == "lora-r8-lr0.0001-s5"
