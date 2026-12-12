"""Run the small model over a split and save its answers.

    python -m evals.predict adapter heldout --adapter adapter
    python -m evals.predict adapter-enforced heldout --adapter adapter --enforce
    python -m evals.predict base-enforced heldout --full-prompt --enforce
"""
import argparse
from pathlib import Path

from evals.store import Store, load_receipts
from slotfill.model import Extractor
from slotfill.prompt import full


def main():
    args = argparse.ArgumentParser()
    args.add_argument("name")
    args.add_argument("split", choices=("dev", "heldout"))
    args.add_argument("--adapter", type=Path)
    args.add_argument("--full-prompt", action="store_true")
    args.add_argument("--enforce", action="store_true")
    args.add_argument("--batch", type=int, default=8)
    args.add_argument("--limit", type=int)
    args = args.parse_args()
    receipts = load_receipts()
    store = Store(args.name, args.split)
    todo = [r for r in receipts.values() if r["split"] == args.split and r["id"] not in store.done][:args.limit]
    todo.sort(key=lambda r: len(r["text"]))  # similar lengths share a batch, so little time goes on padding
    extractor = Extractor(args.adapter, full(receipts) if args.full_prompt else None)
    for start in range(0, len(todo), args.batch):
        batch = todo[start:start + args.batch]
        for row, answer in zip(batch, extractor.answer([r["text"] for r in batch], args.enforce)):
            store.add(row["id"], answer)
    print(f"{args.name} {args.split}: {len(store.done)} saved")


if __name__ == "__main__":
    main()
