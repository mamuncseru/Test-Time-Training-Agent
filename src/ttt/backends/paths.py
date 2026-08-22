"""Resolve a model id to its local snapshot directory.

Slurm jobs on this cluster have no outbound network, and `HF_HUB_OFFLINE=1` is
not sufficient on transformers 4.57: `AutoTokenizer.from_pretrained("Qwen/...")`
still calls the Hub API from `_patch_mistral_regex`, which raises rather than
falling back to the cache. Passing a *local directory* short-circuits that path
entirely, so every load in this project goes through `resolve()`.

The alternative — pinning an older transformers — would diverge from the
sibling projects on this host for no benefit.
"""

from __future__ import annotations

import glob
import os

HF_HUB = os.environ.get("TTT_HF_HUB", os.path.expanduser("~/.cache/huggingface/hub"))

# Models this project actually uses, with the exact revision resolved at load
# time from whatever the cache holds.
KNOWN = (
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-0.5B-Instruct",
    "Qwen/Qwen2.5-1.5B-Instruct",
    "sentence-transformers/all-MiniLM-L6-v2",
)


def resolve(model_id: str) -> str:
    """Return a local snapshot path for `model_id`, or the id itself if the
    cache does not have it (so a networked login node can still fetch)."""
    if os.path.isdir(model_id):
        return model_id
    slug = "models--" + model_id.replace("/", "--")
    snaps = sorted(glob.glob(os.path.join(HF_HUB, slug, "snapshots", "*")))
    for s in snaps:
        if os.path.exists(os.path.join(s, "config.json")):
            return s
    return model_id


def is_cached(model_id: str) -> bool:
    return resolve(model_id) != model_id


def missing() -> list[str]:
    return [m for m in KNOWN if not is_cached(m)]
