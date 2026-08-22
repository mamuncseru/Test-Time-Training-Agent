"""Prompt construction, verbalizers, and the label-scoring policy.

Classification is scored by **label log-likelihood**, not by sampling: the
prompt ends on an answer cue and each candidate verbalizer is scored as a
continuation. Nothing is decoded, so eval has no temperature, no seed, and no
sampling variance — which matters here because the effect being measured is
expected to be a few points, and decoding noise alone can be that large.

Two decisions in here are load-bearing and easy to get wrong:

**Demonstrations are clean by default.** The prompt was authored in-domain; the
traffic drifted. That is the deployment situation test-time training is *for*,
and it is also the harder one — matched (corrupted) demos hand the model a
free in-context example of the shift, which is a different intervention that
would be confounded with adaptation. `demo_shift="matched"` exists so that
confound can be measured rather than argued about.

**Verbalizer length bias is not silently normalized away.** "Technology" is
more tokens than "World", so a raw summed log-probability is biased toward the
short labels. Rather than pick a normalization here, the backend returns the
raw per-label vector *and* the token counts, and `Scoring` is applied in
analysis. That way one run supports every normalization instead of baking one
in and discovering later that the headline depended on it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from .shift import suite as S
from .shift.base import Item
from .shift.datasets import spec


@dataclass(frozen=True)
class Template:
    name: str
    instruction: str
    body: str  # formatted with {unit} and {text}
    cue: str  # the answer cue the continuation follows
    verbalizers: tuple[str, ...]
    sep: str = "\n\n"


TEMPLATES: dict[str, tuple[Template, ...]] = {
    "ag_news": (
        Template(
            name="topic",
            instruction="Classify the topic of each news article.",
            body="{unit}: {text}",
            cue="Topic:",
            verbalizers=("World", "Sports", "Business", "Technology"),
        ),
        Template(
            name="section",
            instruction="Each item is a news story. Name the newspaper section it belongs in.",
            body="Story: {text}",
            cue="Section:",
            verbalizers=("World", "Sports", "Business", "Technology"),
        ),
        Template(
            name="terse",
            instruction="",
            body="{text}",
            cue="Category:",
            verbalizers=("World", "Sports", "Business", "Technology"),
        ),
    ),
    "sst2": (
        Template(
            name="sentiment",
            instruction="Classify the sentiment of each movie review excerpt.",
            body="{unit}: {text}",
            cue="Sentiment:",
            verbalizers=("negative", "positive"),
        ),
        Template(
            name="opinion",
            instruction="Decide whether the critic liked the film.",
            body="Excerpt: {text}",
            cue="Verdict:",
            verbalizers=("negative", "positive"),
        ),
        Template(
            name="terse",
            instruction="",
            body="{text}",
            cue="Sentiment:",
            verbalizers=("negative", "positive"),
        ),
    ),
}


def template(base: str, name: str = "") -> Template:
    opts = TEMPLATES[base]
    if not name:
        return opts[0]
    for t in opts:
        if t.name == name:
            return t
    raise KeyError(f"unknown template {name!r} for {base!r}; have {[t.name for t in opts]}")


class Scoring(str, Enum):
    """How a raw per-label log-probability vector becomes a prediction."""

    SUM = "sum"  # total log-prob of the verbalizer; biased toward short labels
    MEAN = "mean"  # per-token; corrects length, over-corrects for rare labels
    CALIBRATED = "calibrated"  # SUM minus the score on a content-free input


@dataclass(frozen=True)
class PromptSpec:
    base: str
    template: str = ""
    n_demos: int = 4
    demo_shift: str = "clean"  # "clean" | "matched"
    seed: int = 0

    def with_demos(self, n: int) -> "PromptSpec":
        """Used by the compute-matched baseline, which buys more demos with the
        FLOPs the TTT arm spends on gradients."""
        return PromptSpec(self.base, self.template, n, self.demo_shift, self.seed)


@dataclass(frozen=True)
class Prompt:
    text: str
    continuations: tuple[str, ...]  # index i scores label i
    n_demos: int
    spec: PromptSpec


@lru_cache(maxsize=64)
def _demo_pool(base: str, seed: int) -> tuple[Item, ...]:
    """A fixed, class-balanced demo pool drawn from `dev` and never elsewhere.

    Held constant across every item in a cell. Resampling demos per item would
    add a variance source of the same order as the effect, and it would make
    the paired frozen/TTT comparison unpaired in the one place it matters most.
    """
    return tuple(S.cell(base, "none", 0, "dev", n=64, seed=seed))


def demos(ps: PromptSpec, *, shift: str = "none", severity: int = 0) -> list[Item]:
    pool = _demo_pool(ps.base, ps.seed)
    n_classes = len(spec(ps.base).label_names)
    by_class: dict[int, list[Item]] = {}
    for it in pool:
        by_class.setdefault(it.label, []).append(it)
    # Round-robin over classes so a k-shot prompt is as balanced as k allows,
    # then interleave rather than block, since a prompt that lists all of class
    # 0 before class 1 induces a strong recency bias toward the last class.
    out: list[Item] = []
    k = 0
    while len(out) < ps.n_demos:
        cls = sorted(by_class)[len(out) % n_classes]
        if k >= len(by_class[cls]):
            break
        out.append(by_class[cls][k])
        if len(out) % n_classes == 0:
            k += 1
    if ps.demo_shift == "matched" and shift != "none":
        out = [S.corrupt(d, shift, severity) for d in out]
    return out


def build(item: Item, ps: PromptSpec) -> Prompt:
    t = template(ps.base, ps.template)
    unit = spec(ps.base).unit
    ds = demos(ps, shift=item.shift, severity=item.severity)

    blocks: list[str] = []
    if t.instruction:
        blocks.append(t.instruction)
    for d in ds:
        blocks.append(
            f"{t.body.format(unit=unit, text=d.text)}\n{t.cue} {t.verbalizers[d.label]}"
        )
    blocks.append(f"{t.body.format(unit=unit, text=item.text)}\n{t.cue}")

    return Prompt(
        text=t.sep.join(blocks),
        # The leading space belongs to the continuation, not the cue: BPE
        # tokenizers encode " World" as one token and "World" after a space as
        # a different, rarer one, and getting this wrong costs several points
        # of accuracy for reasons that have nothing to do with adaptation.
        continuations=tuple(" " + v for v in t.verbalizers),
        n_demos=len(ds),
        spec=ps,
    )


def calibration_prompt(ps: PromptSpec) -> Prompt:
    """The same prompt with a content-free input, for `Scoring.CALIBRATED`.

    Contextual calibration (Zhao et al., 2021): whatever the model predicts for
    "N/A" is its prior from the prompt format alone, and subtracting it removes
    the format's own bias. Worth having because prompt-format bias and
    adaptation both move the same numbers, and they must not be confusable.
    """
    t = template(ps.base, ps.template)
    stub = Item(
        uid=f"__calib__:{ps.base}",
        text="N/A",
        label=0,
        label_names=t.verbalizers,
        base=ps.base,
        shift="none",
        severity=0,
        clean_text="N/A",
    )
    return build(stub, ps)
