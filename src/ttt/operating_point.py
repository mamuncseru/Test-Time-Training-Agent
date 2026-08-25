"""The operating point, chosen by Phase 0b measurement rather than by taste.

Kept in code so that "which cells did the benchmark run on" is a value the
harness imports, not a claim in a document that can drift away from what was
actually executed. The numbers beside each cell are the frozen 0.5B accuracy at
that cell on `val` at n=150, recorded here so a later regression is obvious.
"""

from __future__ import annotations

from .tasks import PromptSpec, Scoring

MODEL = "Qwen/Qwen2.5-0.5B"
SCALE_CHECK = "Qwen/Qwen2.5-1.5B-Instruct"

# 0-shot beat every k in {2,4,8,16} and costs 3.9x less. See ROADMAP Phase 0b §3.
N_DEMOS = 0
SCORING = Scoring.SUM

CLEAN_ACC = {"ag_news": 0.807, "sst2": 0.887}
CHANCE = {"ag_news": 0.25, "sst2": 0.50}

# Degraded but still discriminating: >= chance + 0.10, <= clean - 0.15,
# majority class < 0.70.
HEADROOM: tuple[tuple[str, str, int], ...] = (
    ("ag_news", "leet", 4),        # 0.493
    ("ag_news", "disemvowel", 4),  # 0.573
    ("ag_news", "case", 3),        # 0.587
    ("ag_news", "keyboard", 4),    # 0.593
    ("ag_news", "case", 4),        # 0.607
    ("ag_news", "leet", 3),        # 0.620
    ("ag_news", "homoglyph", 4),   # 0.647
    ("sst2", "leet", 4),           # 0.607
    ("sst2", "diacritic", 3),      # 0.620
    ("sst2", "keyboard", 4),       # 0.620
    ("sst2", "case", 3),           # 0.640
    ("sst2", "case", 4),           # 0.667
    ("sst2", "leet", 3),           # 0.667
    ("sst2", "homoglyph", 4),      # 0.693
    ("sst2", "disemvowel", 3),     # 0.713
    ("sst2", "diacritic", 2),      # 0.733
)

# Adaptation must not damage these. Two kinds: the clean control, and shifts the
# frozen model already handles (fragmentation <= 1.42x). A method that buys
# accuracy on HEADROOM by losing it here has not earned anything.
CONTROLS: tuple[tuple[str, str, int], ...] = (
    ("ag_news", "none", 0),          # 0.807
    ("ag_news", "word_shuffle", 4),  # 0.747, 1.00x fragmentation
    ("ag_news", "spacing", 4),       # 0.780, 1.15x
    ("ag_news", "template", 4),      # 0.793, 1.42x
    ("sst2", "none", 0),             # 0.887
    ("sst2", "word_shuffle", 4),     # 0.853
    ("sst2", "spacing", 4),          # 0.867
    ("sst2", "template", 4),         # 0.907
)

# Low accuracy, but the model has stopped discriminating rather than merely
# degraded (majority class >= 0.70). Reported separately: "recovery" means
# something different here, and this is the same signature Phase 3 has to watch
# for when entropy minimization is the objective.
COLLAPSED: tuple[tuple[str, str, int], ...] = (
    ("ag_news", "diacritic", 3),  # 0.433, majority 0.71
    ("ag_news", "diacritic", 4),  # 0.333, majority 0.88
    ("sst2", "diacritic", 4),     # 0.527, majority 0.84
    ("sst2", "disemvowel", 4),    # 0.667, majority 0.70
)


def prompt_spec(base: str, n_demos: int | None = None) -> PromptSpec:
    return PromptSpec(base, n_demos=N_DEMOS if n_demos is None else n_demos)
