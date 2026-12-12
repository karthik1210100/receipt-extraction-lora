"""Turn CORD's labels, which copy the print on the receipt, into one clean record.

Every rule here is listed in docs/LABELS.md. The rules read the label only. They never look at a
model's answer and never repair a label that does not add up.
"""
import re

PERCENT = re.compile(r"\d+(?:[.,]\d+)?\s*%")
NUMBER = re.compile(r"\d[\d.,]*(?: \d{3}\b)?")


def _as_list(value) -> list:
    return value if isinstance(value, list) else [] if value is None else [value]


def amount(printed: str) -> int | None:
    """Rupiah as a whole number. Signs and brackets go: a discount is stored as a positive amount."""
    numbers = NUMBER.findall(PERCENT.sub("", printed))
    if not numbers:
        return None
    number = numbers[-1].replace(" ", "").rstrip(".,")
    # Both "," and "." separate thousands, so only one or two digits at the end are a fraction.
    whole, fraction = re.fullmatch(r"(.*?)(?:[.,](\d{1,2}))?", number).groups()
    return round(float(f"{re.sub(r'[.,]', '', whole)}.{fraction or 0}"))


def quantity(printed: str) -> int | float | None:
    """Here a separator is always a decimal point: "0,292X" is 292 grams and "1,000" is one."""
    number = re.search(r"\d+(?:[.,]\d+)?", printed)
    if not number:
        return None
    value = float(number[0].replace(",", "."))
    return int(value) if value.is_integer() else value


def _first(values, read):
    return next((v for v in map(read, _as_list(values)) if v is not None), None)


def _sum(values) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _line(cord: dict) -> dict:
    return {
        "name": " ".join(" ".join(_as_list(cord.get("nm"))).split()) or None,
        "quantity": _first(cord.get("cnt"), quantity),
        "unit_price": _first(cord.get("unitprice"), amount),
        "discount": _sum(map(amount, _as_list(cord.get("discountprice")))),
        "line_price": _first(cord.get("price"), amount),
    }


def _lines(menu) -> list[dict]:
    """Each item, then its paid extras as lines of their own. Free options ("No Ice") are left out."""
    lines = []
    for item in _as_list(menu):
        lines.append(_line(item))
        lines.extend(line for line in map(_line, _as_list(item.get("sub"))) if line["line_price"])
    return [line for line in lines if any(value is not None for value in line.values())]


def _merge(blocks) -> dict:
    """A block that CORD split in two becomes one. The first block wins where both have a value."""
    return {key: value for block in reversed(_as_list(blocks)) for key, value in block.items()}


def to_record(cord: dict) -> dict:
    summary, total = _merge(cord.get("sub_total")), _merge(cord.get("total"))
    return {
        "items": _lines(cord.get("menu")),
        "subtotal": _first(summary.get("subtotal_price"), amount),
        "discount": _first(summary.get("discount_price"), amount),
        "service": _sum(_first(summary.get(key), amount) for key in ("service_price", "othersvc_price")),
        "tax": _first(summary.get("tax_price"), amount),
        "total": _first(total.get("total_price"), amount),
    }
