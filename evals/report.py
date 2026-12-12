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


def curve() -> dict:
    """Line-item F1 against the number of training receipts, with the prompted models as fixed levels."""
    examples = {"n100": 100, "n200": 200, "n400": 400, SHIPPED: sum(r["split"] == "train" for r in receipts().values())}
    points = [{"examples": examples[s], **{key: result(s)[key] for key in ("summary", "item_f1", "exact")}} for s in CURVE]
    return {"points": points, "claude": {s: result(s)["item_f1"] for s in CLAUDE}}


def main_rows() -> list[list[str]]:
    rows = []
    for system, name in SYSTEMS.items():
        r = result(system)
        rows.append([name, percent(r["valid"]), percent(r["summary"]), percent(r["item_f1"]), percent(r["exact"])])
    return rows


MAIN_HEAD = ["System", "Valid", "Summary fields", "Line items (F1)", "Whole receipt"]


def web_table() -> str:
    def row(cells, tag):
        first, *rest = cells
        scope = "col" if tag == "th" else "row"
        return f'<tr><th scope="{scope}">{first}</th>{"".join(f"<{tag}>{cell}</{tag}>" for cell in rest)}</tr>'

    return f"""<section class="results">
    <h2>{VERDICT[recommend({g["id"]: g["pass"] for g in gates()})]}</h2>
    <p>200 held-out receipts. "Whole receipt" means every item and every amount matches the label.</p>
    <div class="sheet scroll"><table>
      <thead>{row(MAIN_HEAD, "th")}</thead>
      <tbody>{"".join(row(cells, "td") for cells in main_rows())}</tbody>
    </table></div>
  </section>"""


VERDICT = {"adapter": "Ship the tuned model.", "prompt": "Ship the prompt."}


def field_table() -> str:
    systems = (*CLAUDE, SHIPPED)
    rows = [[field.capitalize(), *(f"{result(s)['fields'][field]['right']} of {result(s)['fields'][field]['of']}" for s in systems)] for field in SUMMARY]
    return table(["Where the receipt or the answer has a value", *("Sonnet", "Haiku", "Tuned")], rows)


def copies() -> str:
    """What training on copies of held-out receipts would have done."""
    had_copy = lambda name: receipts()[name]["had_copy"]
    rows = [[label, percent(result(system, had_copy)["item_f1"]), percent(result(system, lambda n: not had_copy(n))["item_f1"]), percent(result(system)["item_f1"])]
            for label, system in (("Copies removed (the model in this repository)", SHIPPED), ("Copies left in the training set", "leaky"), ("Claude Haiku, prompted", "haiku"))]
    count = sum(had_copy(name) for name in scores(SHIPPED))
    return table(["Line items (F1)", f"On the {count} with a copy", f"On the other {len(scores(SHIPPED)) - count}", "On all 200"], rows)


def readme() -> str:
    passed = {g["id"]: g["pass"] for g in gates()}
    gap = {metric: difference(SHIPPED, "haiku", metric) for metric in ("summary", "item_f1", "exact")}
    between = lambda d: f"{points(d[0])} (95% interval {100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
    safe = {s: accepted_by_import(s) for s in (*CLAUDE, SHIPPED)}
    batch = batch_seconds()
    cost_rows = [[SYSTEMS[s], dollars(price(s)), dollars(price(s) * VOLUME / 1000), f"{p95(seconds(s)):.1f} s"] for s in CLAUDE]
    cost_rows += [["Tuned model, own GPU always on", dollars(price(SHIPPED)), dollars(price(SHIPPED) * VOLUME / 1000), f"{p95(seconds(SHIPPED)):.1f} s"],
                  ["Tuned model, GPU rented only for a nightly batch", dollars(cost.busy_only(batch)), dollars(cost.busy_only(batch) * VOLUME / 1000), "next morning"]]
    spent = sum(row["cost_usd"] for s in CLAUDE for row in answers(s).values())
    curve_rows = [[p["examples"], percent(p["summary"]), percent(p["item_f1"]), percent(p["exact"])] for p in curve()["points"]]
    return f"""**200 held-out receipts, each system run once.**

{table(MAIN_HEAD, main_rows())}

"Line items" counts an item as right only when the name, quantity, unit price, discount and line price all match.
"Whole receipt" needs every item and every summary amount. Against Haiku, the tuned model is {between(gap["summary"])}
on summary fields, {between(gap["item_f1"])} on line items and {between(gap["exact"])} on whole receipts.

**The ship gates, set before the run.**

{table(["Gate", "Pass mark", "Measured", "Result"], [[g["name"], g["mark"], g["measured"], "pass" if g["pass"] else "**fail**"] for g in gates()], left=4)}

**Recommendation: {VERDICT[recommend(passed)].lower()}** The rule was fixed in advance: the adapter ships only if the first four gates all pass.

**Cost and speed.**

{table(["", "Per 1,000", f"{VOLUME:,} a month", "p95 for one receipt"], cost_rows)}

The always-on GPU beats Sonnet above {cost.break_even(price("sonnet")):,.0f} receipts a month and Haiku above {cost.break_even(price("haiku")):,.0f}.
In batches one GPU gets through about {cost.capacity(batch):,.0f} a month. The {2 * len(answers("haiku"))} Claude calls behind this table cost ${spent:.2f}.

**How many labels does it take?** Same settings and the same number of training steps each time.

{table(["Training receipts", *MAIN_HEAD[2:]], curve_rows)}

**What copies would have done.** {sum(r["had_copy"] for r in receipts().values())} of the 200 held-out receipts also sit in CORD's training split, word for word or nearly.

{copies()}

**The import check.** Code adds up the lines and totals, and sends what does not fit to a person.

{table(["", "Accepted", "Wrong total among them", "Sent to a person", "Of those, really wrong"], [[SYSTEMS[s] if s != SHIPPED else "Qwen3.5 0.8B, tuned, schema enforced", safe[s]["accepted"], safe[s]["wrong_total"], safe[s]["sent_to_person"], safe[s]["sent_and_not_exact"]] for s in safe])}"""


PAGES = {"README.md": readme, "docs/LABELS.md": label_noise}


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
