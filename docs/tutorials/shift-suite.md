# 01 · Meet the graded shift suite

In this tutorial you will inspect the 11 deterministic corruptions, see how the
90 evaluation cells are structured, and compare corruptions that fragment
tokenization against controls that leave tokens intact.

Runs on CPU in under a second.

## 1. Inspect families, cells, and deterministic corruptions

```python
from ttt.shift import corruptions as C, suite as S

print("Families:", C.families())
print("Total cells:", len(S.all_cells()))
it = S.cell("ag_news", "none", 0, "val", n=4)[0]
print("UID:", it.uid, "| label:", it.label_names[it.label])
print("clean:       ", it.clean_text[:72])
for shift in ("leet", "homoglyph", "diacritic", "word_shuffle", "template"):
    c = S.corrupt(it, shift, severity=3)
    print(f"{shift:13s}", repr(c.text[:72]))
```

Output:

```text
Families: {'control': ['none'], 'encoding': ['diacritic', 'homoglyph'], 'framing': ['template'], 'layout': ['case', 'spacing'], 'lexical': ['word_dropout', 'word_shuffle'], 'orthographic': ['disemvowel', 'keyboard', 'leet', 'transpose']}
Total cells: 90
UID: ag_news:3933 | label: Sports
clean:        Tigers are right on target AUBURN, Ala. -- Jason Campbell passed for a c
leet          '7i93rs ar3 ri9h7 on 7arget AUBURN, 414. -- Jas0n Campbel1 passed f0r 4 c'
homoglyph     'Тigеrѕ arе rіght on target AUBURN, Аlа. -- Jason Camрbеll pаsѕed for а с'
diacritic     'Ťîgers áre rîgḩt ón̂ tárgȩţ AUBURN̂, Äļá. -- Ja̧son Câmp̌bȩl̈l̂ pas̈šed '
word_shuffle  'Tigers right are target on Ala. AUBURN, -- Jason passed Campbell for car'
template      '"  Tigers are right on target AUBURN, Ala.\n  -- Jason Campbell passed fo'
```

Look closely at `homoglyph`: to human eyes it looks almost identical to `clean`,
because Latin characters (`a`, `e`, `o`, `c`, `p`, ...) were swapped for
visually identical Cyrillic/Greek codepoints. To a BPE tokenizer, those words
shatter into unfamiliar byte/subword pieces (2.19× tokens at s3, 2.71× at s4).

By contrast, `word_shuffle` permutes adjacent words while keeping the exact same
token multiset (1.00× fragmentation), and `template` wraps the text in markup
without touching any character inside a word.

## 2. Why `cell()` holds item identities fixed

Calling `S.cell(base, shift, severity, split, n=150, seed=0)` always selects the
exact same underlying `n` balanced items before applying `(shift, severity)`.
That means a severity curve `s0 → s1 → s2 → s3 → s4` tracks the *same* 150
documents getting progressively harder rather than 150 fresh draws per severity.

The RNG for each corruption is seeded from `hashlib.blake2b` over
`(uid, name, severity)` (in `src/ttt/shift/corruptions.py`), never Python's
process-salted `hash()`, so two runs on different machines always produce
identical strings.

## 3. Disjoint splits and the unlabeled pool

`src/ttt/shift/suite.py` permutes each base dataset once with `SPLIT_SEED = 17`
and carves four disjoint ranges in fixed order: `pool | dev | val | test`.

- `pool` is carved first (`1,500` items for `ag_news`, `150` for `sst2`) so
  growing `dev` later can never move an item into or out of the unlabeled
  adaptation pool returned by `S.unlabeled_pool(base, shift, severity)`.
- `dev` supplies the fixed in-context demonstrations (`tasks.demos()`).
- `val` is used for Phase 0b probes and hyperparameter selection.
- `test` is held out for the final Phase 5 benchmark.
