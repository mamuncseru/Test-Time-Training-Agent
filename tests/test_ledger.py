"""The compute contract, in arithmetic.

The LoRA test is the one that matters. A plausible-looking ledger that charges
LoRA `2·r/d·NT` for its backward pass would make test-time training look about
twice as cheap as it is, and the headline of this project is a cost comparison.
"""

from ttt.ledger import CallLedger

N = 500_000_000  # a 0.5B model
T = 1_000  # tokens


def test_forward_is_2nt():
    led = CallLedger()
    led.forward(tag="frozen.answer", model="m", n_params=N, tokens=T)
    assert led.total.flops == 2 * N * T


def test_full_finetune_step_is_6nt():
    led = CallLedger()
    led.forward(tag="ttt.adapt", model="m", n_params=N, tokens=T)
    led.backward(tag="ttt.adapt", model="m", n_params=N, n_trainable=N, tokens=T)
    assert led.total.flops == 6 * N * T


def test_lora_step_is_about_4nt_not_2nt():
    """Activation gradients still traverse every frozen layer."""
    n_lora = 1_000_000  # r=8 adapters on a 0.5B model, ~0.2% of params
    led = CallLedger()
    led.forward(tag="ttt.adapt", model="m", n_params=N, tokens=T)
    led.backward(tag="ttt.adapt", model="m", n_params=N, n_trainable=n_lora, tokens=T)
    ratio = led.total.flops / (N * T)
    assert 4.0 < ratio < 4.01, ratio
    # and the saving is visible in exactly one term, not smeared across all three
    assert led.total.flops_act_grad == 2 * N * T
    assert led.total.flops_weight_grad == 2 * n_lora * T


def test_optim_scales_with_trainable_only():
    led = CallLedger()
    led.optim(tag="ttt.adapt", model="m", n_trainable=1_000_000)
    assert 0 < led.total.flops < 0.001 * (N * T)  # counted, and negligible


def test_tags_separate_adaptation_from_answering():
    led = CallLedger()
    led.forward(tag="ttt.adapt", model="m", n_params=N, tokens=T)
    led.backward(tag="ttt.adapt", model="m", n_params=N, n_trainable=N, tokens=T)
    led.forward(tag="ttt.answer", model="m", n_params=N, tokens=T)
    led.forward(tag="frozen.answer", model="m", n_params=N, tokens=T)

    assert led.by_tag("ttt.adapt").flops == 6 * N * T
    assert led.by_tag("ttt.answer").flops == 2 * N * T
    assert led.tags_with_prefix("ttt").flops == 8 * N * T
    assert led.by_tag("frozen.answer").flops == 2 * N * T
    # the headline overhead ratio this project reports
    assert led.tags_with_prefix("ttt").flops / led.by_tag("frozen.answer").flops == 4.0


def test_by_kind_and_reset():
    led = CallLedger()
    led.forward(tag="a", model="m", n_params=N, tokens=T)
    led.backward(tag="a", model="m", n_params=N, n_trainable=N, tokens=T)
    assert led.by_kind("forward").entries == 1
    assert led.by_kind("backward").entries == 1
    assert led.total.tokens == 2 * T
    led.reset()
    assert led.total.entries == 0 and led.tags() == []


def test_timed_records_elapsed():
    led = CallLedger()
    with led.timed() as t:
        sum(range(10_000))
    assert t[0] > 0


def test_summary_is_json_shaped():
    led = CallLedger()
    led.forward(tag="a", model="m", n_params=N, tokens=T)
    s = led.summary()
    assert set(s) == {"total", "by_tag", "by_kind"}
    assert s["by_tag"]["a"]["flops"] == 2 * N * T


def test_tokens_fwd_counts_each_token_once():
    """`tokens` is token-*passes*: a step charges the same tokens to both the
    forward and the backward. Dividing FLOPs by it makes a 4NT LoRA step read
    as 2NT — which is exactly the error the compute contract exists to prevent,
    and it was live in bench/verify_runtime.py until the A40 run caught it."""
    led = CallLedger()
    led.forward(tag="ttt.adapt", model="m", n_params=N, tokens=T)
    led.backward(tag="ttt.adapt", model="m", n_params=N, n_trainable=1_000_000, tokens=T)

    assert led.total.tokens == 2 * T  # two passes over T tokens
    assert led.total.tokens_fwd == T  # T distinct tokens

    nt = led.total.flops / (N * led.total.tokens_fwd)
    assert 4.0 < nt < 4.01, nt


def test_tokens_fwd_survives_prefix_aggregation():
    led = CallLedger()
    led.forward(tag="ttt.adapt", model="m", n_params=N, tokens=T)
    led.backward(tag="ttt.adapt", model="m", n_params=N, n_trainable=N, tokens=T)
    led.forward(tag="ttt.answer", model="m", n_params=N, tokens=T)
    assert led.tags_with_prefix("ttt").tokens_fwd == 2 * T
