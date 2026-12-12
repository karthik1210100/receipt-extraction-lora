"""Score answers against labels, and decide whether the accounting import would take a record."""
import random
from collections import Counter

from slotfill.schema import ITEM, SUMMARY

ROUNDING = 100  # rupiah, under one US cent: tills round the total to the nearest coin


def _key(item: dict) -> tuple:
    # CORD puts the words of some names in the wrong order, so any order counts as the same name.
    name = None if item["name"] is None else " ".join(sorted(item["name"].casefold().split()))
    return (name, *(item[field] for field in ITEM[1:]))


def score(label: dict, answer: dict | None) -> dict:
    """What one answer got right. No valid record means nothing right, not even the empty fields."""
    expected = Counter(map(_key, label["items"]))
    found = Counter(map(_key, answer["items"])) if answer else Counter()
    summary = {field: answer is not None and answer[field] == label[field] for field in SUMMARY}
    return {
        "valid": answer is not None,
        "summary": summary,
        "printed": {field: label[field] is not None or (answer or {}).get(field) is not None for field in SUMMARY},
        "items": {"right": (expected & found).total(), "predicted": found.total(), "labelled": expected.total()},
        "exact": answer is not None and all(summary.values()) and expected == found,
    }


def rates(scores: list[dict]) -> dict:
    items = {key: sum(s["items"][key] for s in scores) for key in ("right", "predicted", "labelled")}
    return {
        "documents": len(scores),
        "valid": sum(s["valid"] for s in scores) / len(scores),
        "summary": sum(sum(s["summary"].values()) for s in scores) / (len(scores) * len(SUMMARY)),
        "item_f1": 2 * items["right"] / ((items["predicted"] + items["labelled"]) or 1),
        "exact": sum(s["exact"] for s in scores) / len(scores),
        # Only documents where the label or the answer has a value, so empty fields cannot flatter a system.
        "fields": {field: {"right": sum(s["summary"][field] and s["printed"][field] for s in scores),
                           "of": sum(s["printed"][field] for s in scores)} for field in SUMMARY},
    }


def bootstrap(scores: list, statistic, rounds: int = 2000) -> tuple[float, float]:
    """95% interval from resampling whole documents. `scores` may hold pairs, for a paired difference."""
    pick = random.Random(0)
    values = sorted(statistic(pick.choices(scores, k=len(scores))) for _ in range(rounds))
    return values[int(rounds * 0.025)], values[int(rounds * 0.975) - 1]


def import_problems(record: dict | None) -> list[str]:
    """Why the import would send this document to a person. It never sees the label."""
    if record is None:
        return ["not a valid record"]
    problems = []
    for item in record["items"]:
        if None not in (item["quantity"], item["unit_price"], item["line_price"]):
            # A weight is printed to the gram, so a weighed line can be slightly off.
            if abs(item["quantity"] * item["unit_price"] - item["line_price"]) > max(1, item["line_price"] / 1000):
                problems.append(f"{item['name']}: quantity times unit price is not the line price")
    if not record["items"]:
        problems.append("no line items")
    if record["total"] is None:
        return [*problems, "no total"]
    amount = {field: record[field] or 0 for field in SUMMARY}
    lines = sum((item["line_price"] or 0) - (item["discount"] or 0) for item in record["items"])
    before = amount["subtotal"] if record["subtotal"] is not None else lines
    if abs(lines - before) > len(record["items"]):
        problems.append("the lines do not add up to the subtotal")
    after = before - amount["discount"] + amount["service"]
    # Many tills print prices with the tax already inside them.
    if min(abs(after + amount["tax"] - amount["total"]), abs(after - amount["total"])) > ROUNDING:
        problems.append("the subtotal, discount, service and tax do not add up to the total")
    return problems
