import json

from slotfill.schema import parse

GOOD = {
    "items": [{"name": "ES TEH", "quantity": 2, "unit_price": 5000, "discount": None, "line_price": 10000}],
    "subtotal": 10000, "discount": None, "service": None, "tax": 1000, "total": 11000,
}


def test_a_complete_record_parses():
    assert parse(json.dumps(GOOD)) == GOOD


def test_a_code_fence_around_the_json_is_allowed():
    assert parse(f"```json\n{json.dumps(GOOD)}\n```") == GOOD


def test_text_around_the_json_is_not_allowed():
    assert parse("Here you go: " + json.dumps(GOOD)) is None


def test_missing_and_extra_keys_are_refused():
    assert parse(json.dumps({k: v for k, v in GOOD.items() if k != "tax"})) is None
    assert parse(json.dumps({**GOOD, "currency": "IDR"})) is None


def test_wrong_types_are_refused():
    assert parse(json.dumps({**GOOD, "total": "11,000"})) is None
    assert parse(json.dumps({**GOOD, "total": 11000.5})) is None
    assert parse(json.dumps({**GOOD, "total": True})) is None
    assert parse(json.dumps({**GOOD, "items": None})) is None


def test_an_item_name_may_be_unknown_but_not_empty():
    assert parse(json.dumps({**GOOD, "items": [{**GOOD["items"][0], "name": None}]}))
    assert parse(json.dumps({**GOOD, "items": [{**GOOD["items"][0], "name": ""}]})) is None


def test_cut_off_or_empty_output_is_refused():
    assert parse(json.dumps(GOOD)[:-5]) is None
    assert parse("") is None
    assert parse(None) is None
