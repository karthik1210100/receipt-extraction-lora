"""Where receipts come from and where answers go: one JSON line per receipt, per system, per split."""
import json
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "evals/results"


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def load_receipts() -> dict[str, dict]:
    return {row["id"]: row for row in read_lines(ROOT / "data/receipts.jsonl")}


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
