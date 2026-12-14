"""Turn the saved answers into every number in README.md, docs/RESULTS.md, docs/LABELS.md and the model card.

    python -m evals.report            exit 1 if a page does not match the saved results
    python -m evals.report --write    update the pages

Nothing here calls a model. It scores the saved answers again each time.
"""
import math
import sys
from collections import Counter
from functools import cache

from evals import cost
from evals.show import scored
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
TUNED = "Qwen3.5 0.8B, tuned, schema enforced"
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


def p50(seconds) -> float:
    ordered = sorted(seconds)
    return ordered[math.ceil(len(ordered) / 2) - 1]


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


def prompt_to_ship(results: dict[str, dict], prices: dict[str, float]) -> str:
    """The cheapest prompted model that is valid 99% of the time and within 2 points of the best prompted one."""
    best = {metric: max(r[metric] for r in results.values()) for metric in ("summary", "item_f1")}
    good = [s for s, r in results.items() if r["valid"] >= 0.99 and all(best[m] - r[m] <= 0.02 for m in best)]
    if not good:
        raise ValueError("no prompted model meets the rule in docs/DESIGN.md")
    return min(good, key=prices.get)


def verdict() -> str:
    if recommend({g["id"]: g["pass"] for g in gates()}) == "adapter":
        return "Ship the tuned model"
    chosen = prompt_to_ship({s: result(s) for s in CLAUDE}, {s: price(s) for s in CLAUDE})
    return f"Ship the prompt, with {SYSTEMS[chosen].removesuffix(', prompted')}"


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
    labels = [r["label"] for r in pool]
    found = Counter(problem for label in labels for problem in {p.split(": ")[-1] for p in import_problems(label)})
    clean = sum(not import_problems(label) for label in labels)
    items = [(item, " ".join(r["text"].split())) for r in pool for item in r["label"]["items"]]
    discounted = sum(any(item["discount"] for item in label["items"]) for label in labels)
    return f"""{clean} of the {len(pool)} pool labels ({percent(clean / len(pool))}) pass the import check that the server uses. The others:

{table(["What is wrong with the label", "Receipts"], [[problem[0].upper() + problem[1:], count] for problem, count in found.most_common()])}

Most receipts without a total are ones where only the payment was labelled. Of {len(items):,} items,
{sum(item["name"] is None for item, _ in items)} have no name in the label, and {sum(item["name"] is not None and item["name"] not in text for item, text in items)} have a name whose words are not in that order in the text.
Some of those names run over two lines. In others CORD put the words in the wrong order, so the scores
ignore word order in names. {discounted} receipts ({percent(discounted / len(pool))}) have a discount on a single item."""


def splits() -> str:
    count = Counter(r["split"] for r in receipts().values())
    pool_texts = {r["text"] for r in receipts().values() if r["split"] != "heldout"}
    heldout = [r for r in receipts().values() if r["split"] == "heldout"]
    return f"""| Split | Receipts | Used for |
|---|---:|---|
| Training | {count["train"]} | Training the adapter, and the four examples in the prompt |
| Development | {count["dev"]} | Every choice: the prompt's wording, the learning rate, how names are compared. Drawn at random from pool receipts that have no near-copy in the pool |
| Removed | {count["copy"]} | Nothing, except to measure what they would have done |
| Held out | {count["heldout"]} | CORD's own validation and test splits. Run once, at the end |

**The copies.** CORD contains some receipts more than once. {sum(r["had_copy"] for r in heldout)} of the {len(heldout)} held-out receipts have a near-copy in
the pool, and for {sum(r["text"] in pool_texts for r in heldout)} of them the text is the same to the letter. Training on those would test memory."""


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
    <h2>{verdict()}</h2>
    <p>200 held-out receipts. "Whole receipt" means every item and every amount matches the label.</p>
    <div class="sheet scroll"><table>
      <thead>{row(MAIN_HEAD, "th")}</thead>
      <tbody>{"".join(row(cells, "td") for cells in main_rows())}</tbody>
    </table></div>
  </section>"""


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


def photos() -> str:
    """The same receipts, read from the photo by a real OCR program."""
    rows = []
    for system, name in (("haiku", SYSTEMS["haiku"]), (SHIPPED, TUNED)):
        clean, read = result(system), result(f"{system}-ocr")
        rows.append([name, *(f"{percent(clean[m])} → {percent(read[m])}" for m in ("summary", "item_f1", "exact"))])
    return table(["Clean text → OCR text", *MAIN_HEAD[2:]], rows)


def looped(system: str) -> int:
    """Answers that stopped at the length limit, which is where enforced answers can still be invalid."""
    return sum(row["output_tokens"] >= 1024 for row in answers(system).values())


def training() -> dict:
    return read_json(ROOT / "adapter/training.json")


def cost_table() -> str:
    batch = batch_seconds()
    rows = [(SYSTEMS[s], price(s), f"{p50(seconds(s)):.1f} s", f"{p95(seconds(s)):.1f} s") for s in CLAUDE]
    rows += [("Tuned model, own GPU always on", price(SHIPPED), f"{p50(seconds(SHIPPED)):.1f} s", f"{p95(seconds(SHIPPED)):.1f} s"),
             ("Tuned model, GPU rented only for a nightly batch", cost.busy_only(batch), "next morning", "next morning")]
    return table(["", "Per 1,000", f"{VOLUME:,} a month", "p50", "p95"],
                 [[name, dollars(each), dollars(each * VOLUME / 1000), *times] for name, each, *times in rows])


def readme() -> str:
    between = lambda d: f"{points(d[0])} ({100 * d[1]:+.1f} to {100 * d[2]:+.1f})"
    gaps = [[SYSTEMS[s].removesuffix(", prompted"), *(between(difference(SHIPPED, s, m)) for m in ("summary", "item_f1", "exact"))] for s in CLAUDE]
    return f"""**200 held-out receipts, each system run once.**

{table(MAIN_HEAD, main_rows())}

A line item is right only when its name, quantity, unit price, discount and line price all match the label.
"Whole receipt" needs every item and every amount. Enforcing the schema cannot save an answer that never ends:
the untuned model repeated an item until the length limit on {looped("base-enforced")} receipts.

How far the tuned model, schema enforced, is ahead of each Claude model, with a 95% interval:

{table(["Against", *MAIN_HEAD[2:]], gaps)}

**The ship gates, set before the run.**

{table(["Gate", "Pass mark", "Measured", "Result"], [[g["name"], g["mark"], g["measured"], "pass" if g["pass"] else "**fail**"] for g in gates()], left=4)}

**{verdict()}.** The rule was fixed in advance: the adapter ships only if the first four gates all pass.

**Cost and time for one receipt.**

{cost_table()}

The always-on GPU becomes cheaper than Sonnet above {cost.break_even(price("sonnet")):,.0f} receipts a month, and cheaper than Haiku above {cost.break_even(price("haiku")):,.0f}.

[All results](docs/RESULTS.md): how many labels it takes, what copied receipts would have done, text from a
real OCR program, and how good the import check is."""


DEV = {
    "haiku-first-prompt": "Claude Haiku 5.5, first prompt",
    "haiku": "Claude Haiku 5.5, final prompt",
    "sonnet": "Claude Sonnet 5.5, final prompt",
    "all": "Qwen3.5 0.8B tuned, learning rate 2e-4 (kept)",
    "lr5e-4": "Qwen3.5 0.8B tuned, learning rate 5e-4",
}


def development() -> str:
    rows = []
    for system, name in DEV.items():
        r = rates(list(scored("dev", system, receipts()).values()))
        rows.append([name, r["documents"], percent(r["valid"]), percent(r["summary"]), percent(r["item_f1"]), percent(r["exact"])])
    return table(["System", "Receipts", *MAIN_HEAD[1:]], rows)


def spent() -> float:
    """Dollars for every Claude call whose answer is saved in this repository."""
    return sum(row.get("cost_usd", 0) for path in RESULTS.glob("*/*.jsonl") for row in read_lines(path))


def details() -> str:
    safe = {s: accepted_by_import(s) for s in (*CLAUDE, SHIPPED)}
    intervals = [[SYSTEMS.get(s) if s != SHIPPED else TUNED, *("{} ({} to {})".format(percent(result(s)[m]), *map(percent, interval(s, m))) for m in ("summary", "item_f1", "exact"))]
                 for s in (*CLAUDE, SHIPPED)]
    run = training()
    return f"""## With 95% intervals

{table(MAIN_HEAD[:1] + MAIN_HEAD[2:], intervals)}

## Field by field

{field_table()}

## How many labels does it take?

The same settings and the same {run["steps"]} training steps each time, so a smaller set is seen more often.
All with the schema enforced.

{table(["Training receipts", *MAIN_HEAD[2:]], [[p["examples"], *(percent(p[m]) for m in ("summary", "item_f1", "exact"))] for p in curve()["points"]])}

## What copied receipts would have done

{sum(r["had_copy"] for r in receipts().values())} of the 200 held-out receipts also sit in CORD's training split, word for word or nearly. They were
taken out of training. A second adapter was trained with them left in.

{copies()}

Two cautions. The second adapter also had {sum(r["split"] == "copy" for r in receipts().values())} more receipts to learn from, so some of its gain is more data,
not memory. And the tuned model does better on the receipts that had a copy even with the copies removed,
while Haiku does not. Receipts from the same shops, too different to count as copies, are still in training.
The other {len(scores(SHIPPED)) - sum(had_copy for had_copy in (receipts()[n]["had_copy"] for n in scores(SHIPPED)))} receipts are the fairer test of a new layout.

## Text from a real OCR program

CORD's text was corrected by people. Here the same 200 photos were read by RapidOCR, with its default settings
and nothing corrected.

{photos()}

Most of the loss is in quantities. RapidOCR often misses a lone "1" in front of an item, so "1 x 17,000" arrives
as "x 17,000". Names come next, from letters and spaces it misreads. A better OCR setup would lose less. This
shows how much clean text flatters every system here, not how good OCR can be.

## The import check

Code adds up the lines and the totals. What does not fit goes to a person.

{table(["", "Accepted", "Wrong total among them", "Anything wrong among them", "Sent to a person", "Of those, really wrong"], [[SYSTEMS[s] if s != SHIPPED else TUNED, *(safe[s][k] for k in ("accepted", "wrong_total", "not_exact", "sent_to_person", "sent_and_not_exact"))] for s in safe])}

## What it took

| | |
|---|---:|
| Training time on the laptop GPU | {run["minutes"]:.0f} minutes |
| GPU memory at the peak of training | {run["peak_gpu_gb"]:.1f} GB |
| Trained weights | {run["trained_parameters"]:,} |
| Receipts one GPU can read in a month, in batches of {latency()["batches"]["size"]} | {cost.capacity(batch_seconds()):,.0f} |
| Every saved Claude call, development and held out | {dollars(spent())} |

## The development receipts

Every choice was made on these 80 receipts: the prompt's wording, the adapter's learning rate, and how names
are compared. The small models here have the schema enforced.

{development()}"""


def model_card() -> str:
    run = training()
    return f"""| | |
|---|---|
| Base model | [{run["base"]}](https://huggingface.co/{run["base"]}) at revision `{run["revision"][:12]}` |
| Training data | {run["examples"]} labelled receipts from CORD v2 |
| LoRA | rank {run["rank"]}, alpha {run["alpha"]}, on every linear layer, {run["trained_parameters"]:,} weights |
| Training | {run["steps"]} steps of {run["batch"]} receipts ({run["passes"]} passes), learning rate {run["learning_rate"]}, seed {run["seed"]} |
| Held-out result | {percent(result(SHIPPED)["summary"])} of summary fields, {percent(result(SHIPPED)["item_f1"])} F1 on line items, {percent(result(SHIPPED)["exact"])} of whole receipts |"""


NOISE_NOTE = """A wrong label costs every system the same. It may cost a prompted model slightly more than a tuned one, because
the tuned model can learn a habit of the labellers that no rule states. Held-out labels were not changed,
not even the ones that are clearly wrong."""

PAGES = {"README.md": readme, "docs/RESULTS.md": details, "adapter/README.md": model_card, "docs/LABELS.md": lambda: f"{label_noise()}\n\n{NOISE_NOTE}\n\n## Splits\n\n{splits()}"}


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
