"""What 1,000 documents cost, from published prices. All figures are US dollars, read on 2026-12-12."""

# Input, input read from the cache, and output, per million tokens.
# https://platform.claude.com/docs/en/about-claude/pricing
CLAUDE = {"claude-haiku-5-5": (0.10, 0.01, 0.50), "claude-sonnet-5-5": (2.00, 0.10, 10.00)}

# RunPod Secure Cloud, RTX A5000 with 24 GB. https://www.runpod.io/pricing
# It is a faster card than the laptop GPU the speed was measured on, so the real cost would be no higher.
GPU_HOURLY = 0.27
HOURS_IN_MONTH = 730


def claude(answers: list[dict], cached: bool = True) -> float:
    """Per 1,000 documents.

    The rules and examples are the same in every request, so a running service reads them from the cache.
    The largest cached part seen in the run is that fixed prompt. The one-time cache write is left out.
    """
    full, read, output = CLAUDE[answers[0]["model"]]
    fixed = max(a["usage"]["cache_read_input_tokens"] for a in answers) if cached else 0
    total = 0
    for usage in (a["usage"] for a in answers):
        tokens = usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]
        total += fixed * read + (tokens - fixed) * full + usage["output_tokens"] * output
    return 1000 * total / 1e6 / len(answers)


def always_on(documents_a_month: float) -> float:
    """Per 1,000 documents, for one GPU rented all month, idle time included."""
    return 1000 * GPU_HOURLY * HOURS_IN_MONTH / documents_a_month


def busy_only(seconds: float) -> float:
    """Per 1,000 documents, for a GPU paid for only while it works."""
    return 1000 * GPU_HOURLY * seconds / 3600


def break_even(cost_per_1000: float) -> float:
    """Documents a month above which the always-on GPU is cheaper than this price."""
    return 1000 * GPU_HOURLY * HOURS_IN_MONTH / cost_per_1000


def capacity(seconds: float) -> float:
    """Documents one GPU can answer in a month without a break."""
    return HOURS_IN_MONTH * 3600 / seconds
