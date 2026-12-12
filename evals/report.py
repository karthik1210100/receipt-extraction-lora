"""Turn the saved answers into every number in README.md and docs/LABELS.md.

    python -m evals.report            exit 1 if a page does not match the saved results
    python -m evals.report --write    update the pages

Nothing here calls a model. It scores the saved answers again each time.
"""
import math
import sys
from collections import Counter
from functools import cache

from evals import cost
from evals.store import RESULTS, ROOT, load_receipts, read_json, read_lines
from slotfill.metrics import bootstrap, import_problems, rates, score
from slotfill.schema import SUMMARY, parse

SYSTEMS = {
    "sonnet": "Claude Sonnet 5.5, prompted",
    "haiku": "Claude Haiku 5.5, prompted",
    "base": "Qwen3.5 0.8B, same prompt",
    "base-enforced": "The same, schema enforced",
    "adapter": "Qwen3.5 0.8B, tuned",
    "adapter-enforced": "The same, schema enforced",
}
CLAUDE = ("sonnet", "haiku")
SHIPPED = "adapter-enforced"
CURVE = ("n100", "n200", "n400", SHIPPED)
VOLUME = 40_000
START, END = "<!-- results -->", "<!-- /results -->"


@cache
def receipts() -> dict[str, dict]:
    return load_receipts()


@cache
def answers(system: str) -> dict[str, dict]:
    rows = {row["id"]: row for row in read_lines(RESULTS / "heldout" / f"{system}.jsonl")}
    expected = {name for name, r in receipts().items() if r["split"] == "heldout"}
    if set(rows) != expected:
        raise SystemExit(f"{system} has answers for {len(rows)} of {len(expected)} held-out receipts")
    return rows


@cache
def scores(system: str) -> dict[str, dict]:
    return {name: score(receipts()[name]["label"], parse(row["output"])) for name, row in sorted(answers(system).items())}


def result(system: str, keep=lambda name: True) -> dict:
    return rates([s for name, s in scores(system).items() if keep(name)])


def interval(system: str, metric: str) -> tuple[float, float]:
    return bootstrap(list(scores(system).values()), lambda sample: rates(sample)[metric])


def difference(system: str, other: str, metric: str) -> tuple[float, float, float]:
    """How far `system` is ahead of `other`, with a 95% interval from the same resampled receipts."""
    pairs = [(scores(system)[name], scores(other)[name]) for name in scores(system)]

    def ahead(sample):
        mine, theirs = zip(*sample)
        return rates(list(mine))[metric] - rates(list(theirs))[metric]

    return ahead(pairs), *bootstrap(pairs, ahead)


def p95(seconds) -> float:
    """The time that 95% of requests were at or under. Always one of the measured times."""
    ordered = sorted(seconds)
    return ordered[math.ceil(len(ordered) * 0.95) - 1]


@cache
def latency() -> dict:
    return read_json(RESULTS / "latency.json")


def seconds(system: str) -> list[float]:
    if system in CLAUDE:
        return [row["seconds"] for row in answers(system).values()]
    return latency()["one at a time"]["seconds"]


def batch_seconds() -> float:
    """Seconds per document when the small model works through batches."""
    return latency()["batches"]["seconds"] / latency()["batches"]["documents"]


def price(system: str) -> float:
    """Per 1,000 documents at the broker's volume."""
    return cost.claude(list(answers(system).values())) if system in CLAUDE else cost.always_on(VOLUME)


def accepted_by_import(system: str) -> dict:
    records = {name: parse(row["output"]) for name, row in answers(system).items()}
    accepted = [name for name, record in records.items() if not import_problems(record)]
    return {
        "accepted": len(accepted),
        "wrong_total": sum(not scores(system)[name]["summary"]["total"] for name in accepted),
        "not_exact": sum(not scores(system)[name]["exact"] for name in accepted),
        "sent_to_person": len(records) - len(accepted),
        "sent_and_not_exact": sum(not scores(system)[name]["exact"] for name in records if name not in accepted),
    }


def gates() -> list[dict]:
    free, enforced = result("adapter"), result(SHIPPED)
    best = {metric: max(CLAUDE, key=lambda s: result(s)[metric]) for metric in ("summary", "item_f1")}
    behind = {metric: result(best[metric])[metric] - enforced[metric] for metric in best}
    cheapest, fastest = min(CLAUDE, key=price), min(CLAUDE, key=lambda s: p95(seconds(s)))
    safe = accepted_by_import(SHIPPED)
    wrong = safe["wrong_total"] / safe["accepted"]
    return [
        {"id": "schema", "name": "Schema", "mark": "99% valid when free, 100% when enforced",
         "measured": f"{percent(free['valid'])} free, {percent(enforced['valid'])} enforced",
         "pass": free["valid"] >= 0.99 and enforced["valid"] == 1},
        {"id": "fields", "name": "Fields", "mark": "At most 2 points behind the best prompted Claude",
         "measured": f"summary {points(-behind['summary'])}, line items {points(-behind['item_f1'])}",
         "pass": max(behind.values()) <= 0.02},
        {"id": "cost", "name": "Cost", "mark": f"Cheaper than the cheapest prompted Claude at {VOLUME:,} a month",
         "measured": f"{dollars(price(SHIPPED))} against {dollars(price(cheapest))} per 1,000",
         "pass": price(SHIPPED) < price(cheapest)},
        {"id": "speed", "name": "Speed", "mark": "p95 no longer than the fastest prompted Claude",
         "measured": f"{p95(seconds(SHIPPED)):.1f} s against {p95(seconds(fastest)):.1f} s",
         "pass": p95(seconds(SHIPPED)) <= p95(seconds(fastest))},
        {"id": "import", "name": "Safe import", "mark": "At most 2% of accepted records have a wrong total",
         "measured": f"{safe['wrong_total']} of {safe['accepted']} ({percent(wrong)})", "pass": wrong <= 0.02},
    ]


def recommend(passed: dict[str, bool]) -> str:
    return "adapter" if all(passed[gate] for gate in ("schema", "fields", "cost", "speed")) else "prompt"


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def points(value: float) -> str:
    return f"{100 * value:+.1f} points"


def dollars(value: float) -> str:
    return f"${value:.2f}"


def table(head: list, rows: list[list], left: int = 1) -> str:
    """A Markdown table with the first `left` columns on the left and numbers on the right."""
    rule = ["---" if i < left else "---:" for i in range(len(head))]
    return "\n".join(f"| {' | '.join(map(str, cells))} |" for cells in [head, rule, *rows])


def replace_block(page: str, block: str) -> str:
    before, after = page.index(START) + len(START), page.index(END)
    return f"{page[:before]}\n{block}\n{page[after:]}"


def label_noise() -> str:
    pool = [r for r in receipts().values() if r["split"] != "heldout"]
    found = Counter(problem.split(": ")[-1] for r in pool for problem in {p.split(": ")[-1] for p in import_problems(r["label"])})
    clean = sum(not import_problems(r["label"]) for r in pool)
    items = [item for r in pool for item in r["label"]["items"]]
    scrambled = sum(item["name"] is not None and item["name"] not in " ".join(r["text"].split()) for r in pool for item in r["label"]["items"])
    rows = [[problem[0].upper() + problem[1:], count] for problem, count in found.most_common()]
    return f"""Counted on the {len(pool)} pool receipts, with the same import check that the server uses. {clean} pass it ({percent(clean / len(pool))}).

{table(["What is wrong with the label", "Receipts"], rows)}

Of {len(items):,} items, {sum(item["name"] is None for item in items)} have no name in the label, and {scrambled} have a name that does not appear
in that order in the text. Some of those run over two lines. In others CORD has put the words in the
wrong order, so the scores here ignore word order in names. Most receipts with no total are ones
where only the payment was labelled."""


PAGES = {}


def main():
    stale = []
    for name, block in PAGES.items():
        path = ROOT / name
        page = path.read_text()
        updated = replace_block(page, block())
        if "--write" in sys.argv:
            path.write_text(updated)
        elif updated != page:
            stale.append(name)
    if stale:
        sys.exit(f"{', '.join(stale)} do not match the saved results. Run: python -m evals.report --write")


if __name__ == "__main__":
    main()
