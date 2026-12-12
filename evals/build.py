"""Build data/receipts.jsonl (text, label and split of all 1,000 receipts) from data/raw/cord.jsonl."""
import json
import random
import re
from itertools import combinations
from pathlib import Path

from slotfill.lines import to_text
from slotfill.normalise import to_record

ROOT = Path(__file__).parent.parent
RAW, OUT = ROOT / "data/raw/cord.jsonl", ROOT / "data/receipts.jsonl"
COPY = 0.7  # at or above this, pairs in the training pool were the same receipt or the same order
DEV_SIZE = 80


def _grams(text: str) -> set[str]:
    text = " ".join(re.split(r"\s+", text.casefold()))
    return {text[i:i + 4] for i in range(len(text) - 3)} or {text}


def _overlap(a: set, b: set) -> float:
    return len(a & b) / len(a | b)


def similarity(a: str, b: str) -> float:
    """Shared four-letter runs over all four-letter runs."""
    return _overlap(_grams(a), _grams(b))


def assign(texts: dict[str, str], dev_size: int = DEV_SIZE) -> tuple[dict[str, str], set[str]]:
    """The split of every receipt, and the held-out receipts that had a copy in the pool."""
    grams = {name: _grams(text) for name, text in sorted(texts.items())}
    pool = [name for name in grams if name.startswith("train")]
    heldout = [name for name in grams if name not in set(pool)]
    pairs = [(h, p) for h in heldout for p in pool if _overlap(grams[h], grams[p]) >= COPY]
    removed = {p for _, p in pairs}
    clean = [name for name in pool if name not in removed]
    twins = {name for pair in combinations(clean, 2) if _overlap(*(grams[n] for n in pair)) >= COPY for name in pair}
    dev = set(random.Random(0).sample([name for name in clean if name not in twins], dev_size))
    splits = dict.fromkeys(heldout, "heldout")
    splits |= {name: "copy" if name in removed else "dev" if name in dev else "train" for name in pool}
    return splits, {h for h, _ in pairs}


def main():
    raw = [json.loads(line) for line in RAW.read_text().splitlines()]
    texts = {r["id"]: to_text([word for line in r["cord"]["valid_line"] for word in line["words"]]) for r in raw}
    splits, copied = assign(texts)
    with OUT.open("w") as out:
        for r in raw:
            row = {"id": r["id"], "split": splits[r["id"]], "had_copy": r["id"] in copied, "text": texts[r["id"]],
                   "label": to_record(r["cord"]["gt_parse"])}
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print({split: list(splits.values()).count(split) for split in ("train", "dev", "copy", "heldout")}, len(copied), "held-out receipts had a copy")


if __name__ == "__main__":
    main()
