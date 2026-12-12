"""Download the CORD v2 annotations (not the photos) and write data/raw/cord.jsonl.

Reads only the `ground_truth` column of each parquet file over HTTP range requests, so it
moves a few megabytes instead of 2.3 GB.
"""
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

REVISION = "7f0115a4b758a71d6473b8d085751692da2fef98"
REPO = f"datasets/naver-clova-ix/cord-v2@{REVISION}/data"
OUT = Path(__file__).parent.parent / "data/raw/cord.jsonl"


def main():
    fs = HfFileSystem()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as out:
        for split in ("train", "validation", "test"):
            number = 0
            for path in sorted(fs.glob(f"{REPO}/{split}-*.parquet")):
                with fs.open(path, block_size=2**20) as file:
                    for batch in pq.ParquetFile(file).iter_batches(columns=["ground_truth"], batch_size=50):
                        for value in batch.column(0).to_pylist():
                            out.write(json.dumps({"id": f"{split}-{number:03d}", "cord": json.loads(value)}) + "\n")
                            number += 1
            print(split, number)


if __name__ == "__main__":
    main()
