import json
import threading
import urllib.error
import urllib.request

import pytest

from slotfill.schema import dump
from slotfill.serve import make_server

GOOD = {"items": [{"name": "TEH", "quantity": 1, "unit_price": None, "discount": None, "line_price": 5000}],
        "subtotal": None, "discount": None, "service": None, "tax": None, "total": 5000}


class FakeExtractor:
    """Answers with whatever it is given, so the server can be tested without a model."""

    def answer(self, texts, enforce):
        assert enforce
        return [{"output": text} for text in texts]


@pytest.fixture
def ask():
    server = make_server(FakeExtractor(), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def send(body: bytes, path="/extract"):
        request = urllib.request.Request(f"http://127.0.0.1:{server.server_port}{path}", data=body, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=5) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            return error.code, json.load(error)

    yield send
    server.shutdown()
    server.server_close()


def test_a_record_that_adds_up_is_imported(ask):
    assert ask(dump(GOOD).encode()) == (200, {"record": GOOD, "send_to": "import", "problems": []})


def test_a_record_that_does_not_add_up_goes_to_a_person(ask):
    status, reply = ask(dump({**GOOD, "total": 9000}).encode())
    assert status == 200
    assert reply["send_to"] == "person"
    assert reply["problems"]


def test_an_answer_outside_the_schema_goes_to_a_person_without_a_record(ask):
    assert ask(b"TOTAL 5,000") == (200, {"record": None, "send_to": "person", "problems": ["not a valid record"]})


def test_bad_requests_get_a_clear_answer(ask):
    assert ask(b"  ")[0] == 400
    assert ask(b"\xff\xfe")[0] == 400
    assert ask(b"x" * 20_001)[0] == 413
    assert ask(b"x", path="/other")[0] == 404
