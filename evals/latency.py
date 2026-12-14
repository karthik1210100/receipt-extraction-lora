"""Time the tuned model on this machine's GPU: one request at a time through the server, then 8 at a time.

    python -m evals.latency --vllm http://127.0.0.1:8458     through vLLM, the way it would be served
    python -m evals.latency                                  through transformers, loaded here
"""
import argparse
import json
import subprocess
import threading
import time
import urllib.request

from evals.store import RESULTS, inputs, read_lines
from slotfill.schema import dump, parse
from slotfill.serve import make_server

AT_ONCE = 8


def one_at_a_time(url: str, texts: list[str]) -> tuple[list[float], list[dict]]:
    times, records = [], []
    for text in texts:
        start = time.perf_counter()
        with urllib.request.urlopen(urllib.request.Request(url, data=text.encode(), method="POST")) as reply:
            records.append(json.load(reply)["record"])
        times.append(round(time.perf_counter() - start, 3))
    return times, records


def at_once(extractor, texts: list[str]) -> float:
    start = time.perf_counter()
    for at in range(0, len(texts), AT_ONCE):
        extractor.answer(texts[at:at + AT_ONCE], enforce=True)
    return round(time.perf_counter() - start, 1)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--vllm", metavar="URL")
    args = args.parse_args()
    if args.vllm:
        from slotfill.remote import Remote
        extractor, server_name = Remote(args.vllm), "vLLM 0.35 with CUDA graphs"
    else:
        from slotfill.model import ADAPTER, Extractor
        extractor, server_name = Extractor(ADAPTER), "transformers"
    server = make_server(extractor, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/extract"
    one_at_a_time(url, [r["text"] for r in inputs("dev")[:5]])  # warm-up, not counted
    rows = inputs("heldout")
    seconds, records = one_at_a_time(url, [r["text"] for r in rows])
    saved = {row["id"]: parse(row["output"]) for row in read_lines(RESULTS / "heldout/adapter-enforced.jsonl")}
    result = {
        "server": server_name,
        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
        "one at a time": {"seconds": seconds},
        "batches": {"size": AT_ONCE, "documents": len(rows), "seconds": at_once(extractor, sorted((r["text"] for r in rows), key=len))},
        "same records as the saved answers": sum(dump(record) == dump(saved[r["id"]]) for record, r in zip(records, rows) if record and saved[r["id"]]),
    }
    server.shutdown()
    (RESULTS / "latency.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
