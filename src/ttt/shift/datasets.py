"""Base-dataset loaders, reading the local HF cache directly.

Deliberately parquet-first rather than `datasets.load_dataset`: the cluster
nodes have no outbound network from inside a Slurm job, and a loader that works
on the login node and fails on the GPU is a bad trade for a few lines saved.
`load_dataset` is kept only as a fallback for datasets not yet cached.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from functools import lru_cache

HF_HUB = os.environ.get(
    "TTT_HF_HUB", os.path.expanduser("~/.cache/huggingface/hub")
)


@dataclass(frozen=True)
class BaseSpec:
    name: str
    label_names: tuple[str, ...]
    text_field: str
    label_field: str
    glob: str  # relative to HF_HUB
    # A short human description of what the input actually is, used in prompts.
    unit: str
    # Applied at load time, i.e. *before* any corruption. Truncating after
    # corruption would silently change the comparison: `disemvowel` shortens
    # text and `diacritic` lengthens it, so a post-corruption cap would feed
    # each severity a different amount of the underlying document and the
    # severity curve would partly measure truncation.
    max_chars: int | None = None


BASES: dict[str, BaseSpec] = {
    "ag_news": BaseSpec(
        name="ag_news",
        label_names=("World", "Sports", "Business", "Technology"),
        text_field="text",
        label_field="label",
        glob="datasets--ag_news/snapshots/*/data/test-*.parquet",
        unit="Article",
        max_chars=480,  # p99 of the pool is 445; the cap bites on ~1% of items
    ),
    "sst2": BaseSpec(
        name="sst2",
        label_names=("negative", "positive"),
        text_field="sentence",
        label_field="label",
        glob="datasets--glue/snapshots/*/sst2/validation-*.parquet",
        unit="Review",
        max_chars=None,  # longest item is 243 chars; a cap would never fire
    ),
}


def spec(base: str) -> BaseSpec:
    if base not in BASES:
        raise KeyError(f"unknown base {base!r}; have {sorted(BASES)}")
    return BASES[base]


@lru_cache(maxsize=8)
def load_raw(base: str) -> tuple[tuple[str, int], ...]:
    """Return the full evaluation pool as (text, label) pairs, in file order.

    Cached, and returned as a tuple so a caller cannot mutate the shared copy
    and quietly change what every later split sees.
    """
    import pandas as pd

    s = spec(base)
    paths = sorted(glob.glob(os.path.join(HF_HUB, s.glob)))
    if not paths:
        raise FileNotFoundError(
            f"no parquet for {base!r} under {HF_HUB} (pattern {s.glob!r}). "
            "Run scripts/fetch_data.py on a node with network access."
        )
    df = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
    texts = df[s.text_field].astype(str).str.strip()
    labels = df[s.label_field].astype(int)
    rows = [
        (_truncate(t, s.max_chars), int(l))
        for t, l in zip(texts, labels)
        if t and 0 <= int(l) < len(s.label_names)
    ]
    return tuple(rows)


def _truncate(text: str, max_chars: int | None) -> str:
    """Cut at a word boundary, so the cap never creates a fragment that looks
    like an orthographic corruption."""
    if max_chars is None or len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    return text[: cut if cut > max_chars // 2 else max_chars].rstrip()
