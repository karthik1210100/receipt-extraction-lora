import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from slotfill.prompt import messages
from slotfill.remote import Remote
from slotfill.schema import SCHEMA


@pytest.fixture
def vllm():
    """A stand-in for vLLM's chat endpoint that echoes the receipt text back as the answer."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            reply = json.dumps({"choices": [{"message": {"content": body["messages"][-1]["content"]}}],
                                "usage": {"prompt_tokens": 7, "completion_tokens": 3}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen
    server.shutdown()
    server.server_close()


def test_it_asks_for_the_adapter_with_the_same_prompt_and_greedy_decoding(vllm):
    url, seen = vllm
    answers = Remote(url).answer(["receipt one"], enforce=False)
    path, body = seen[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "tuned" and body["messages"] == messages("receipt one")
    assert body["temperature"] == 0 and body["max_tokens"] == 1024
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert "response_format" not in body
    assert answers[0]["output"] == messages("receipt one")[-1]["content"]
    assert (answers[0]["input_tokens"], answers[0]["output_tokens"]) == (7, 3)


def test_enforcing_sends_the_schema_and_every_text_gets_its_own_answer_in_order(vllm):
    url, seen = vllm
    answers = Remote(url).answer(["a", "b", "c"], enforce=True)
    assert all(body["response_format"]["json_schema"]["schema"] == SCHEMA for _, body in seen)
    assert [a["output"] for a in answers] == [messages(t)[-1]["content"] for t in "abc"]
