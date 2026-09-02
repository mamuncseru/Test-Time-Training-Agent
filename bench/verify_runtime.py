#!/usr/bin/env python3
"""Phase 1 verification — the revert contract against the real model.

`tests/test_adapt_runtime.py` checks that the *interface* makes leaks
inexpressible. This checks that the implementation actually honours it on an
A40, with real LoRA, real gradients and real bf16 arithmetic — where the three
silent failure modes live:

  optimizer state leaking across items  -> item k adapts from a warm optimizer
  RNG state leaking across items        -> frozen scores depend on queue position
  numerics masquerading as reversion    -> "restored" is close but not equal

Exits non-zero on any failure, so it can gate the benchmark.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ttt import tasks as T  # noqa: E402
from ttt.adapt.config import AdaptBatch, AdaptConfig  # noqa: E402
from ttt.ledger import CallLedger  # noqa: E402
from ttt.operating_point import MODEL, N_DEMOS  # noqa: E402
from ttt.shift import suite as S  # noqa: E402

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  — ' + detail if detail else ''}", flush=True)
    if not ok:
        FAILURES.append(name)


def main() -> int:
    from ttt.backends.hf import HFHost

    cfg = AdaptConfig(surface="lora", lr=1e-4, steps=5, lora_r=8)
    host = HFHost(MODEL, batch_size=8)
    tok = host.tok

    items = S.cell("ag_news", "leet", 4, "val", n=8)
    ps = T.PromptSpec("ag_news", n_demos=N_DEMOS)
    prompts = [T.build(it, ps) for it in items]
    led = CallLedger()

    print(f"\nmodel={MODEL} dtype={host.dtype} params={host.n_params/1e6:.1f}M")

    # ---- baseline, before any adapter exists -----------------------------
    base_scores = host.score(prompts, ledger=led, tag="frozen.answer")

    print("\n== attach ==")
    host.attach(cfg)
    n_tr = host.n_trainable()
    check("LoRA leaves <1% of parameters trainable", n_tr / host.n_params < 0.01,
          f"{n_tr:,} / {host.n_params:,} = {100*n_tr/host.n_params:.3f}%")
    check("pristine snapshot is non-empty", len(host._pristine) > 0,
          f"{len(host._pristine)} tensors")

    # A freshly attached LoRA has B = 0, so it is the identity function.
    after_attach = host.score(prompts, ledger=led, tag="frozen.answer")
    check("attaching a fresh adapter does not change any score",
          all(a.logprob == b.logprob for a, b in zip(base_scores, after_attach)))

    # ---- adaptation moves the model --------------------------------------
    print("\n== adapt ==")
    def batches_for(it):
        ids = tok(it.text, add_special_tokens=False).input_ids[:256]
        return [AdaptBatch(ids, [1] * len(ids), "clm")]

    tr = host.adapt(batches_for(items[0]), cfg, ledger=led, tag="ttt.adapt")
    print(f"  loss {tr.losses[0]:.4f} -> {tr.losses[-1]:.4f} (delta {tr.loss_delta:+.4f}), "
          f"grad norms {min(tr.grad_norms):.3f}-{max(tr.grad_norms):.3f}, "
          f"{tr.steps_taken} steps, {tr.wall_s*1000:.0f} ms")
    check("the objective decreased", tr.loss_delta < 0, f"{tr.loss_delta:+.4f}")
    check("adaptation did not diverge", not tr.diverged, tr.abort_reason or "clean")
    adapted = host.score(prompts, ledger=led, tag="ttt.answer")
    check("adaptation changed at least one score",
          any(a.logprob != b.logprob for a, b in zip(base_scores, adapted)))
    check("verify_revert() is False while adapted", not host.verify_revert())

    # ---- revert is bit-exact ---------------------------------------------
    print("\n== revert ==")
    host.revert()
    check("verify_revert() is True after revert", host.verify_revert())
    reverted = host.score(prompts, ledger=led, tag="frozen.answer")
    check("every score is bit-identical to baseline",
          all(a.logprob == b.logprob for a, b in zip(base_scores, reverted)),
          f"{sum(a.logprob != b.logprob for a, b in zip(base_scores, reverted))}/{len(prompts)} differ")

    with host.frozen_context():
        disabled = host.score(prompts, ledger=led, tag="frozen.answer")
    check("reverted adapter is equivalent to a disabled adapter",
          all(a.logprob == b.logprob for a, b in zip(reverted, disabled)))

    # ---- the three leaks --------------------------------------------------
    print("\n== leak checks ==")
    traces = []
    for _ in range(6):
        traces.append(host.adapt(batches_for(items[0]), cfg, ledger=led, tag="ttt.adapt").losses)
        host.revert()
    check("optimizer state does not survive an item",
          all(t == traces[0] for t in traces),
          f"{sum(t != traces[0] for t in traces)}/6 traces differ")

    for it in items[:4]:
        host.adapt(batches_for(it), cfg, ledger=led, tag="ttt.adapt")
        host.revert()
    late = host.score(prompts, ledger=led, tag="frozen.answer")
    check("frozen scores do not depend on how many TTT items ran first",
          all(a.logprob == b.logprob for a, b in zip(base_scores, late)))

    # ---- what it costs ----------------------------------------------------
    print("\n== cost ==")
    led2 = CallLedger()
    t0 = time.perf_counter()
    tr = host.adapt(batches_for(items[0]), cfg, ledger=led2, tag="ttt.adapt")
    host.revert()
    adapt_s = time.perf_counter() - t0
    led3 = CallLedger()
    t0 = time.perf_counter()
    host.score([prompts[0]], ledger=led3, tag="frozen.answer")
    score_s = time.perf_counter() - t0

    a = led2.tags_with_prefix("ttt")
    # tokens_fwd, not tokens: a step charges its tokens to both the forward and
    # the backward, so `tokens` would count each one twice and read 4NT as 2NT.
    nt = a.flops / (host.n_params * a.tokens_fwd) if a.tokens_fwd else float("nan")
    print(f"  {cfg.steps} LoRA steps: {a.flops:.3e} FLOPs over {a.tokens_fwd} tokens = {nt:.2f} NT")
    print(f"  weight-grad share of adapt FLOPs: {100*a.flops_weight_grad/a.flops:.2f}%")
    print(f"  wall clock: adapt {adapt_s*1000:.0f} ms, one frozen score {score_s*1000:.0f} ms "
          f"({adapt_s/score_s:.1f}x)")
    check("LoRA step costs ~4NT, not 2NT", 3.9 < nt < 4.1, f"{nt:.3f} NT per step")
    check("weight gradients are a rounding error under LoRA",
          a.flops_weight_grad / a.flops < 0.02,
          f"{100*a.flops_weight_grad/a.flops:.2f}% of adapt FLOPs")

    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else 'FAILURES: ' + ', '.join(FAILURES)}")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
