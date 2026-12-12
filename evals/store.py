"""Where receipts come from and where answers go: one JSON line per receipt, per system, per split."""
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "evals/results"


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def read_json(path: Path):
    return json.loads(path.read_text())


def load_receipts() -> dict[str, dict]:
    return {row["id"]: row for row in read_lines(ROOT / "data/receipts.jsonl")}


def inputs(split: str, ocr: bool = False) -> list[dict]:
    """The receipts of one split. With `ocr`, the text comes from evals/photos.py and not from CORD."""
    rows = [r for r in load_receipts().values() if r["split"] == split]
    if not ocr:
        return rows
    read = {row["id"]: row["text"] for row in read_lines(ROOT / "data/raw/ocr.jsonl")}
    return [{**r, "text": read[r["id"]]} for r in rows]


class Store:
    """Answers saved so far. Each one is written as soon as it exists, so a stopped run can go on."""

    def __init__(self, system: str, split: str):
        self.path = RESULTS / split / f"{system}.jsonl"
        self.done = {row["id"]: row for row in read_lines(self.path)}

    def add(self, name: str, answer: dict):
        self.done[name] = {"id": name, **answer}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as file:
            file.write(json.dumps(self.done[name], ensure_ascii=False) + "\n")


def training_set(receipts: dict[str, dict], size: int | None = None, leaky: bool = False) -> list[dict]:
    """The first `size` training receipts in one fixed shuffled order, so each set contains the smaller ones.

    `leaky` puts back the copies of held-out receipts, to measure how much they would have flattered the score.
    """
    rows = [r for r in receipts.values() if r["split"] == "train"]
    random.Random(0).shuffle(rows)
    if leaky:
        rows += [r for r in receipts.values() if r["split"] == "copy"]
    if size is not None and not 0 < size <= len(rows):
        raise ValueError(f"asked for {size} of {len(rows)} training receipts")
    return rows[:size]
