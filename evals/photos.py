"""Read the held-out photos with a real OCR program, to see what clean text was hiding.

Downloads 480 MB of photos and writes data/raw/ocr.jsonl. Neither is committed: the text can hold shop
names and addresses that CORD left out of its labels. Runs on the CPU.
"""
import json

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rapidocr import RapidOCR

from evals.fetch import REVISION
from evals.store import ROOT
from slotfill.lines import to_text

FILES = {"validation": "data/validation-00000-of-00001-cc3c5779fe22e8ca.parquet", "test": "data/test-00000-of-00001-9c204eb3f4e11791.parquet"}
OUT = ROOT / "data/raw/ocr.jsonl"


def boxes(result) -> list[dict]:
    """RapidOCR's text boxes in the shape CORD uses."""
    if result.boxes is None:
        return []
    return [{"text": text, "quad": {f"{axis}{n}": float(corner[i]) for n, corner in enumerate(box, 1) for i, axis in enumerate("xy")}}
            for box, text in zip(result.boxes, result.txts)]


def main():
    read = RapidOCR(params={"Global.log_level": "error"})
    with OUT.open("w") as out:
        for split, name in FILES.items():
            path = hf_hub_download("naver-clova-ix/cord-v2", name, repo_type="dataset", revision=REVISION)
            number = 0
            for batch in pq.ParquetFile(path).iter_batches(columns=["image"], batch_size=5):
                for image in batch.column(0).to_pylist():
                    text = to_text(boxes(read(image["bytes"])))
                    out.write(json.dumps({"id": f"{split}-{number:03d}", "text": text}, ensure_ascii=False) + "\n")
                    out.flush()
                    number += 1


if __name__ == "__main__":
    main()
