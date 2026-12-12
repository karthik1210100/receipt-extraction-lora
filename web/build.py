"""Build the demo into dist/: python -m web.build"""
import json
import shutil
from pathlib import Path

from evals import cost, report
from slotfill.metrics import import_problems
from slotfill.schema import ITEM, SUMMARY, parse

HERE = Path(__file__).parent
DIST = HERE.parent / "dist"
SHOWN = {"adapter-enforced": "Small model, tuned", "base-enforced": "Small model, not tuned", "haiku": "Claude Haiku", "sonnet": "Claude Sonnet"}


def _alike(label: dict, answer: dict) -> int:
    """How many printed values two items share. A shared name counts double."""
    same = [label[field] is not None and label[field] == answer[field] for field in ITEM]
    return sum(same) + same[0]


def align(labels: list[dict], answers: list[dict]) -> list[tuple[dict | None, dict | None]]:
    """Pair each answered item with the label it most resembles, so the page can mark single wrong values."""
    pairs = sorted(((_alike(a, b), -i, -j) for i, a in enumerate(labels) for j, b in enumerate(answers)), reverse=True)
    partner, used = {}, set()
    for shared, i, j in pairs:
        if shared > 1 and -i not in partner and -j not in used:
            partner[-i] = -j
            used.add(-j)
    paired = [(label, answers[partner[i]] if i in partner else None) for i, label in enumerate(labels)]
    return paired + [(None, answer) for j, answer in enumerate(answers) if j not in used]


def slip(name: str, system: str) -> dict:
    """One system's answer to one receipt, laid next to the label."""
    label, record = report.receipts()[name]["label"], parse(report.answers(system)[name]["output"])
    scored = report.scores(system)[name]
    values = [field for field in SUMMARY if not scored["summary"][field]]
    items = scored["items"]
    return {
        "valid": record is not None,
        "wrong": len(values) + max(items["predicted"], items["labelled"]) - items["right"],
        "items": [[label_item, answer] for label_item, answer in align(label["items"], record["items"] if record else [])],
        "summary": [[field, label[field], (record or {}).get(field), field not in values] for field in SUMMARY],
        "problems": import_problems(record),
    }


def data() -> dict:
    rows = [r for r in report.receipts().values() if r["split"] == "heldout"]
    return {
        "systems": SHOWN,
        "receipts": [{"id": r["id"], "text": r["text"], "slips": {system: slip(r["id"], system) for system in SHOWN}} for r in rows],
        "curve": report.curve(),
        "cost": {"month": cost.GPU_HOURLY * cost.HOURS_IN_MONTH, "volume": report.VOLUME, "capacity": cost.capacity(report.batch_seconds()),
                 "claude": {system: report.price(system) for system in report.CLAUDE}},
    }


def main():
    shutil.rmtree(DIST, ignore_errors=True)
    DIST.mkdir()
    for name in ("style.css", "app.js"):
        shutil.copy(HERE / name, DIST / name)
    (DIST / "data.json").write_text(json.dumps(data(), ensure_ascii=False, separators=(",", ":")))
    (DIST / "index.html").write_text((HERE / "index.html").read_text().replace("<!-- results -->", report.web_table()))
    print(f"Built {DIST.name}/")


if __name__ == "__main__":
    main()
