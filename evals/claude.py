"""Run a Claude model over a split through the Claude CLI and save its answers.

    python -m evals.claude haiku dev          (then heldout, once)

Uses the machine's Claude login. A run can be stopped and started again: receipts already answered are skipped.
"""
import argparse
import json
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

from evals.store import Store, load_receipts
from slotfill.prompt import full
from slotfill.schema import SCHEMA, dump

FLAGS = ["--output-format", "json", "--tools", "", "--setting-sources", "", "--strict-mcp-config",
         "--disable-slash-commands", "--no-session-persistence"]
USAGE = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")


def ask(model: str, system: str, text: str) -> dict:
    command = ["claude", "-p", "--model", model, "--system-prompt", system, "--json-schema", json.dumps(SCHEMA), *FLAGS]
    with tempfile.TemporaryDirectory() as folder:
        done = subprocess.run(command, input=f"Receipt:\n{text}", capture_output=True, text=True, cwd=folder, timeout=180,
                              env={**os.environ, "MAX_THINKING_TOKENS": "0"})
    if done.returncode:
        raise RuntimeError(f"the Claude CLI stopped with code {done.returncode}")
    reply = json.loads(done.stdout)
    record = reply.get("structured_output")
    # Only the record and the counters are kept. The raw reply can repeat details of the login.
    return {
        "output": dump(record) if record else None,
        "model": next(iter(reply["modelUsage"])),
        "usage": {key: reply["usage"][key] for key in USAGE},
        "thinking_tokens": reply["usage"].get("output_tokens_details", {}).get("thinking_tokens", 0),
        "turns": reply["num_turns"],
        "seconds": reply["duration_api_ms"] / 1000,
        "cost_usd": reply["total_cost_usd"],
    }


def main():
    args = argparse.ArgumentParser()
    args.add_argument("model", choices=("haiku", "sonnet"))
    args.add_argument("split", choices=("dev", "heldout"))
    args.add_argument("--limit", type=int)
    args = args.parse_args()
    receipts = load_receipts()
    system = full(receipts)
    store = Store(args.model, args.split)
    todo = [r for r in receipts.values() if r["split"] == args.split and r["id"] not in store.done][:args.limit]
    with ThreadPoolExecutor(4) as pool:
        # The first call goes alone, so the others find the fixed prompt in the cache.
        for group in (todo[:1], todo[1:]):
            for row, answer in zip(group, pool.map(lambda r: ask(args.model, system, r["text"]), group)):
                store.add(row["id"], answer)
    print(f"{args.model} {args.split}: {len(store.done)} saved, ${sum(a['cost_usd'] for a in store.done.values()):.3f}")


if __name__ == "__main__":
    main()
