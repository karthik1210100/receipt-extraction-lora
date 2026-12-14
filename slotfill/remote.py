"""The small model served by vLLM, which is faster than transformers: the same answers over HTTP.

vLLM runs in its own environment (it needs another torch), started as the README shows.
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from slotfill.prompt import messages
from slotfill.schema import SCHEMA


class Remote:
    """Same `answer` as `model.Extractor`, so the server and the timing script can use either."""

    def __init__(self, url: str, model: str = "tuned"):
        self.url, self.model = url.rstrip("/") + "/v1/chat/completions", model

    def ask(self, text: str, enforce: bool, limit: int) -> dict:
        body = {"model": self.model, "messages": messages(text), "temperature": 0, "max_tokens": limit,
                "chat_template_kwargs": {"enable_thinking": False}}
        if enforce:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "receipt", "schema": SCHEMA}}
        start = time.perf_counter()
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            result = json.load(reply)
        return {"output": result["choices"][0]["message"]["content"].strip(), "input_tokens": result["usage"]["prompt_tokens"],
                "output_tokens": result["usage"]["completion_tokens"], "seconds": round(time.perf_counter() - start, 3)}

    def answer(self, texts: list[str], enforce: bool, limit: int = 1024) -> list[dict]:
        """All texts at once: vLLM batches requests that arrive together."""
        with ThreadPoolExecutor(len(texts)) as pool:
            return list(pool.map(lambda text: self.ask(text, enforce, limit), texts))
