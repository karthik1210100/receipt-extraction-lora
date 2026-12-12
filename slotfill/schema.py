"""The record the accounting import accepts, and the only way in: `parse`."""
import json
import re

SUMMARY = ("subtotal", "discount", "service", "tax", "total")
ITEM = ("name", "quantity", "unit_price", "discount", "line_price")

AMOUNT = {"type": ["integer", "null"], "minimum": 0}


def _object(properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


SCHEMA = _object({
    "items": {"type": "array", "items": _object({
        "name": {"type": ["string", "null"], "minLength": 1},
        "quantity": {"type": ["number", "null"], "minimum": 0},
        "unit_price": AMOUNT,
        "discount": AMOUNT,
        "line_price": AMOUNT,
    })},
    **{field: AMOUNT for field in SUMMARY},
})


def is_amount(value) -> bool:
    return value is None or (type(value) is int and value >= 0)


def _is_item(value) -> bool:
    return (
        isinstance(value, dict) and set(value) == set(ITEM)
        and (value["name"] is None or (isinstance(value["name"], str) and value["name"] != ""))
        and (value["quantity"] is None or (type(value["quantity"]) in (int, float) and value["quantity"] >= 0))
        and all(is_amount(value[key]) for key in ("unit_price", "discount", "line_price"))
    )


def is_record(value) -> bool:
    return (
        isinstance(value, dict) and set(value) == {"items", *SUMMARY}
        and isinstance(value["items"], list) and all(map(_is_item, value["items"]))
        and all(is_amount(value[key]) for key in SUMMARY)
    )


def parse(output: str | None) -> dict | None:
    """The record in a model's answer, or None. Only a code fence around the JSON is forgiven."""
    body = re.fullmatch(r"\s*(?:```(?:json)?\s*(.*?)\s*```|(.*?))\s*", output or "", re.DOTALL)
    try:
        value = json.loads(body[1] or body[2])
    except ValueError:
        return None
    return value if is_record(value) else None


def dump(record: dict) -> str:
    """One compact spelling, so the model learns one way to write a record."""
    return json.dumps(record, ensure_ascii=False, separators=(",", ":"))
