"""Time the adapter on this machine's GPU: one request at a time over HTTP, then in batches.

    python -m evals.latency
"""
import json
import threading
import time
import urllib.request

import torch

from evals.store import RESULTS, inputs
from slotfill.model import ADAPTER, Extractor
from slotfill.serve import make_server

BATCH = 8


def one_at_a_time(url: str, texts: list[str]) -> list[float]:
    times = []
    for text in texts:
        start = time.perf_counter()
        urllib.request.urlopen(urllib.request.Request(url, data=text.encode(), method="POST")).read()
        times.append(round(time.perf_counter() - start, 3))
    return times


def in_batches(extractor: Extractor, texts: list[str]) -> float:
    """A nightly batch can sort its receipts by length first, so this does too."""
    texts = sorted(texts, key=len)
    start = time.perf_counter()
    for at in range(0, len(texts), BATCH):
        extractor.answer(texts[at:at + BATCH], enforce=True)
    return round(time.perf_counter() - start, 1)


def main():
    extractor = Extractor(ADAPTER)
    server = make_server(extractor, port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/extract"
    one_at_a_time(url, [r["text"] for r in inputs("dev")[:5]])  # warm-up, not counted
    texts = [r["text"] for r in inputs("heldout")]
    result = {
        "gpu": torch.cuda.get_device_name(),
        "one at a time": {"seconds": one_at_a_time(url, texts)},
        "batches": {"size": BATCH, "documents": len(texts), "seconds": in_batches(extractor, texts)},
        "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }
    server.shutdown()
    (RESULTS / "latency.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
