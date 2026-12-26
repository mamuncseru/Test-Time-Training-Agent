# 02 · Isolation and bit-exact revert

This tutorial walks through two of the project's three contracts on CPU using
`MockHost`:

1. **Isolation:** stripping `label` and `clean_text` before anything reaches an
   adaptation objective.
2. **Bit-exact revert:** attaching an adapter, taking gradient steps, checking
   that scores actually moved, and reverting back to the pristine state.

## 1. Run the contract loop on `MockHost`

```python
from ttt import tasks as T
from ttt.adapt.config import AdaptBatch, AdaptConfig
from ttt.backends.mock import MockHost
from ttt.ledger import CallLedger
from ttt.shift import suite as S

item = S.cell("ag_news", "leet", 4, "val", n=1)[0]
unlabeled = item.unlabeled()
print(
    "Item has label:", hasattr(item, "label"),
    "| UnlabeledItem has label:", hasattr(unlabeled, "label"),
    "| has clean_text:", hasattr(unlabeled, "clean_text"),
)

host = MockHost(n_params=494_032_768, n_trainable_params=4_399_104)
cfg = AdaptConfig(surface="lora", lr=1e-4, steps=5, lora_r=8)
prompt = T.build(item, T.PromptSpec("ag_news", n_demos=0))
ledger = CallLedger()

base = host.score([prompt], ledger=ledger, tag="frozen.answer")[0]
host.attach(cfg)
fp_before = host.fingerprint()

batch = AdaptBatch(input_ids=list(range(1, 65)), loss_mask=[1] * 64, name="clm")
trace = host.adapt([batch], cfg, ledger=ledger, tag="ttt.adapt")
adapted = host.score([prompt], ledger=ledger, tag="ttt.answer")[0]
print(
    f"adapted: verify_revert={host.verify_revert()} "
    f"loss_delta={trace.loss_delta:+.4f} "
    f"scores_changed={adapted.logprob != base.logprob}"
)

host.revert()
reverted = host.score([prompt], ledger=ledger, tag="frozen.answer")[0]
print(
    f"reverted: verify_revert={host.verify_revert()} "
    f"fp_match={host.fingerprint() == fp_before} "
    f"scores_equal={reverted.logprob == base.logprob}"
)
```

Output:

```text
Item has label: True | UnlabeledItem has label: False | has clean_text: False
adapted: verify_revert=False loss_delta=-1.8236 scores_changed=True
reverted: verify_revert=True fp_match=True scores_equal=True
```

## 2. Why `verify_revert()` and `fingerprint()` are both needed

- `fingerprint()` hashes trainable parameter bytes with BLAKE2b for logging.
- `verify_revert()` compares tensors directly (`torch.equal` on `HFHost`)
  against the cloned `_pristine` snapshot taken during `attach()`, so a hash
  collision cannot hide a leak.
- Notice also why `scores_changed=True` is tested alongside `scores_equal=True`
  in `tests/test_adapt_runtime.py`: if `adapt()` were a no-op, the revert check
  would pass vacuously.

## 3. Running the same check on real weights (GPU)

`MockHost` tests the *interface* on CPU. To verify real LoRA tensors, real
`AdamW`, and real `bfloat16` arithmetic on a GPU, run:

```bash
python bench/verify_runtime.py
```

On an A40 with `Qwen/Qwen2.5-0.5B`, this additionally checks that:

- A freshly attached LoRA adapter (`B = 0`) changes 0/8 baseline scores.
- 6 consecutive `adapt()` + `revert()` cycles on the same item produce
  bit-identical loss traces (proving no Adam moment survives an item).
- Frozen scores taken after adapting on 4 items match the initial baseline
  scores bit-for-bit (proving no RNG state leaks across items).
