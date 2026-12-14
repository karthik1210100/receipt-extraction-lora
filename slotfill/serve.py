"""A small HTTP server: receipt text in, a checked record out.

    python -m slotfill.serve --port 8321                            loads the model itself
    python -m slotfill.serve --vllm http://127.0.0.1:8458           or asks vLLM, which is faster
    curl --data-binary $'1 ES TEH  5,000\\nTOTAL  5,000' http://127.0.0.1:8321/extract
"""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from slotfill.metrics import import_problems
from slotfill.schema import parse

LONGEST = 20_000  # bytes; the longest receipt in the data is under 1,000


def make_server(extractor, port: int, host: str = "127.0.0.1") -> ThreadingHTTPServer:
    one_at_a_time = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            if self.path != "/extract":
                return self.reply(404, {"error": "POST the receipt text to /extract"})
            if length > LONGEST:
                return self.reply(413, {"error": f"the text is longer than {LONGEST} bytes"})
            try:
                text = self.rfile.read(length).decode().strip()
            except UnicodeDecodeError:
                text = ""
            if not text:
                return self.reply(400, {"error": "send the receipt as UTF-8 text"})
            with one_at_a_time:
                answer = extractor.answer([text], enforce=True)[0]
            record = parse(answer["output"])
            problems = import_problems(record)
            self.reply(200, {"record": record, "send_to": "person" if problems else "import", "problems": problems})

        def reply(self, status: int, body: dict):
            data = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_):
            """Receipts are private, so requests are not logged."""

    return ThreadingHTTPServer((host, port), Handler)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--port", type=int, default=8321)
    args.add_argument("--vllm", metavar="URL", help="use the model served by vLLM instead of loading it here")
    args = args.parse_args()
    if args.vllm:
        from slotfill.remote import Remote
        extractor = Remote(args.vllm)
    else:
        from slotfill.model import ADAPTER, Extractor  # slow to import, and the tests do not need it
        extractor = Extractor(ADAPTER)
    server = make_server(extractor, args.port)
    print(f"ready on http://127.0.0.1:{server.server_port}/extract", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
