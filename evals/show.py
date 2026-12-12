"""Print the scores of every system on the development split, and optionally its mistakes.

    python -m evals.show [--mistakes haiku]
"""
import argparse
import json

from evals.store import RESULTS, load_receipts, read_lines
from slotfill.metrics import rates, score
from slotfill.schema import SUMMARY, parse


def scored(split: str, system: str, receipts: dict) -> dict[str, dict]:
    rows = read_lines(RESULTS / split / f"{system}.jsonl")
    return {row["id"]: score(receipts[row["id"]]["label"], parse(row["output"])) for row in rows}


def mistakes(system: str, receipts: dict):
    for row in read_lines(RESULTS / "dev" / f"{system}.jsonl"):
        label, answer = receipts[row["id"]]["label"], parse(row["output"])
        result = score(label, answer)
        if result["exact"]:
            continue
        print(f"\n## {row['id']}\n{receipts[row['id']]['text']}")
        for field in SUMMARY:
            if not result["summary"][field]:
                print(f"{field}: label {label[field]}, answer {(answer or {}).get(field)}")
        for item in label["items"]:
            if not answer or item not in answer["items"]:
                print("- label ", json.dumps(item, ensure_ascii=False))
        for item in (answer or {"items": []})["items"]:
            if item not in label["items"]:
                print("+ answer", json.dumps(item, ensure_ascii=False))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--mistakes")
    args = args.parse_args()
    receipts = load_receipts()
    if args.mistakes:
        return mistakes(args.mistakes, receipts)
    for path in sorted((RESULTS / "dev").glob("*.jsonl")):
        result = rates(list(scored("dev", path.stem, receipts).values()))
        print(f"{path.stem:28} n={result['documents']:3} valid {result['valid']:.3f}  summary {result['summary']:.3f}  "
              f"item F1 {result['item_f1']:.3f}  exact {result['exact']:.3f}")


if __name__ == "__main__":
    main()
