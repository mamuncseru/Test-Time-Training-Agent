# Adding an adaptation objective

Phase 2 introduces `src/ttt/adapt/objectives/`, where each self-supervised
adaptation objective builds `list[AdaptBatch]` from an `UnlabeledItem` (and
optional unlabeled context such as `S.unlabeled_pool(...)`).

This guide explains the interface and the automated checks every new objective
must pass.

---

## 1. The input contract: `UnlabeledItem` only

Every non-oracle objective must accept `UnlabeledItem` (`src/ttt/shift/base.py`),
never `Item`:

```python
@dataclass(frozen=True)
class UnlabeledItem:
    uid: str
    text: str
    label_names: tuple[str, ...]
    base: str
    shift: str
    severity: int
```

`UnlabeledItem` has no `label` field and no `clean_text` field. In addition,
`tests/test_isolation.py` scans every `.py` file under
`src/ttt/adapt/objectives/` (except `__init__.py` and the ceiling module
`oracle.py`) and fails the test suite if `.label` or `clean_text` appears
anywhere in the source.

## 2. The output contract: `AdaptBatch`

Token-level cross-entropy objectives return `list[AdaptBatch]`
(`src/ttt/adapt/config.py`):

```python
@dataclass(frozen=True)
class AdaptBatch:
    input_ids: list[int]
    loss_mask: list[int]
    name: str = ""
```

Two rules enforced by `AdaptBatch.__post_init__` and `HFHost._objective_loss`:

1. `len(input_ids) == len(loss_mask)` and `loss_mask` must contain at least one
   `1`.
2. **`loss_mask[i] == 1` means position `i` is a prediction target.** Do *not*
   pre-shift `loss_mask` by one token in the objective. `HFHost._objective_loss`
   handles the causal left-shift (`tgt = ids[:, 1:]`, `tgt_mask = mask[:, 1:]`)
   in one place so an off-by-one cannot sneak into one objective and not others.

For example, a causal-LM objective on the test item's text encodes `item.text`
with `add_special_tokens=False` and sets `loss_mask = [1] * len(ids)`. A
leave-one-out demonstration objective sets `loss_mask` to `0` on prompt prefix
tokens and `1` only on the held-out demonstration's answer tokens.

## 3. Non-token objectives (entropy minimization)

Prediction-entropy minimization operates on the normalized label distribution at
the answer cue rather than on token-level cross-entropy, so it cannot be
expressed as a token `loss_mask`. It will use a dedicated path on `ModelHost`
while still obeying the exact same `UnlabeledItem`, `CallLedger`, and
`verify_revert()` contracts.

## 4. Verification checklist for a new objective

Before running a new objective on `val`:

1. `pytest` passes — including `tests/test_isolation.py::test_no_objective_module_reads_a_label`
   (which automatically un-skips once `src/ttt/adapt/objectives/` exists).
2. Run on `MockHost` first to verify that `CallLedger` bills `ttt.adapt` and
   `ttt.answer` under separate tags and that `verify_revert()` is `True` after
   every item.
3. Verify on GPU that `trace.loss_delta < 0` on `HEADROOM` cells and that
   `CONTROLS` cells (including clean severity 0 and `word_dropout`) are not
   damaged or leaked.
