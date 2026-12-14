"""What 1,000 documents cost, from published prices. All figures are US dollars, read on 2026-12-12."""
from collections import Counter

# Input, input read from the cache, and output, per million tokens.
# https://platform.claude.com/docs/en/about-claude/pricing
CLAUDE = {"claude-haiku-5-5": (0.10, 0.01, 0.50), "claude-sonnet-5-5": (2.00, 0.10, 10.00)}

# RunPod Secure Cloud, RTX A5000 with 24 GB. https://www.runpod.io/pricing
# It is a faster card than the laptop GPU the speed was measured on, so the real cost would be no higher.
GPU_HOURLY = 0.27
HOURS_IN_MONTH = 730


def claude(answers: list[dict], cached: bool = True, thinking: bool = True) -> float:
    """Per 1,000 documents.

    The rules and examples are the same in every request, so a running service reads them from the cache.
    The cache read that most calls in the run made is that fixed prompt. The one-time cache write is left out.
    `thinking=False` prices the output without the model's thinking tokens.
    """
    full, read, output = CLAUDE[answers[0]["model"]]
    reads = Counter(a["usage"]["cache_read_input_tokens"] for a in answers)
    fixed = reads.most_common(1)[0][0] if cached else 0
    total = 0
    for answer in answers:
        usage = answer["usage"]
        tokens = usage["input_tokens"] + usage["cache_creation_input_tokens"] + usage["cache_read_input_tokens"]
        written = usage["output_tokens"] - (0 if thinking else answer.get("thinking_tokens", 0))
        total += fixed * read + (tokens - fixed) * full + written * output
    return 1000 * total / 1e6 / len(answers)


def billed(answers: list[dict]) -> float:
    """Per 1,000 documents, as the Claude CLI itself reported paying for them."""
    return 1000 * sum(a["cost_usd"] for a in answers) / len(answers)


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
