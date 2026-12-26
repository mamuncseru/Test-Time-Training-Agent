# 03 · Honest LoRA FLOP accounting

The headline question of this project is a cost comparison: is a gradient step
at test time worth more than the same FLOPs spent on inference? A ledger that
undercounts LoRA would answer that question dishonestly before any experiment
even runs.

In this tutorial you will bill five LoRA steps and five full-model steps to
`CallLedger` and verify why LoRA costs **4.02 NT** rather than 2 NT.

## 1. Compare LoRA vs. full fine-tuning in `CallLedger`

Using the exact parameter counts of `Qwen/Qwen2.5-0.5B` (494,032,768 total,
4,399,104 trainable under rank-8 LoRA) and 170 tokens per step:

```python
from ttt.ledger import CallLedger

led = CallLedger()
n_total = 494_032_768
n_lora = 4_399_104
T_tok = 170

for tag, n_tr in (("lora", n_lora), ("full", n_total)):
    for _ in range(5):
        led.forward(tag=tag, model="Qwen2.5-0.5B", n_params=n_total, tokens=T_tok)
        led.backward(
            tag=tag, model="Qwen2.5-0.5B",
            n_params=n_total, n_trainable=n_tr, tokens=T_tok,
        )
        led.optim(tag=tag, model="Qwen2.5-0.5B", n_trainable=n_tr)

for tag in ("lora", "full"):
    tot = led.by_tag(tag)
    nt = tot.flops / (n_total * tot.tokens_fwd)
    wg_pct = 100.0 * tot.flops_weight_grad / tot.flops
    print(
        f"{tag:4s}  flops={tot.flops:.3e}  tokens={tot.tokens}  "
        f"tokens_fwd={tot.tokens_fwd}  cost={nt:.2f} NT  wgt_grad={wg_pct:.2f}%"
    )
```

Output:

```text
lora  flops=1.687e+12  tokens=1700  tokens_fwd=850  cost=4.02 NT  wgt_grad=0.44%
full  flops=2.544e+12  tokens=1700  tokens_fwd=850  cost=6.06 NT  wgt_grad=33.01%
```

## 2. Reading the output

- **Forward pass:** $2 N_{\text{total}} T$ in both arms.
- **Activation gradients:** $2 N_{\text{total}} T$ in both arms — gradients
  still propagate through every frozen layer of the base model to reach the
  adapters.
- **Weight gradients:** $2 N_{\text{trainable}} T$. Under full fine-tuning this
  is 33.01% of total FLOPs (bringing the step to ~6 NT). Under rank-8 LoRA it
  drops to **0.44%** of total FLOPs, leaving the step at **4.02 NT**.
- **`tokens` vs. `tokens_fwd`:** Notice `tokens=1700` (5 steps × 170 tokens × 2
  passes) while `tokens_fwd=850` (5 steps × 170 tokens). Dividing FLOPs by
  `tokens` instead of `tokens_fwd` would report 2.01 NT — the exact bug Phase 1
  caught and fixed.

## 3. Tag convention for separating adaptation from answering

In the benchmark, every ledger call is tagged `<arm>.<phase>` (for example
`frozen.answer`, `ttt.adapt`, `ttt.answer`). Calling
`led.tags_with_prefix("ttt")` aggregates total adaptation + answering compute
for the TTT arm, while `led.by_tag("ttt.adapt")` isolates the gradient steps
alone.
