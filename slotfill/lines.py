"""Rebuild the printed lines of a receipt from word boxes, using positions only."""
from math import atan2, cos, sin
from statistics import median


def _slope(words: list[dict]) -> float:
    """How far the photo is turned, read from the top edges of the wider words."""
    edges = [(q["x2"] - q["x1"], q["y2"] - q["y1"]) for q in (w["quad"] for w in words)]
    widest = sorted(edges, key=lambda e: -e[0])[:max(1, len(edges) // 2)]
    return median(atan2(dy, dx) for dx, dy in widest)


def _upright(word: dict, slope: float) -> dict:
    q = word["quad"]
    xs = [q[f"x{n}"] * cos(slope) + q[f"y{n}"] * sin(slope) for n in (1, 2, 3, 4)]
    ys = [q[f"y{n}"] * cos(slope) - q[f"x{n}"] * sin(slope) for n in (1, 2, 3, 4)]
    return {"text": word["text"], "left": min(xs), "right": max(xs), "middle": sum(ys) / 4, "height": max(ys) - min(ys)}


def to_text(words: list[dict]) -> str:
    if not words:
        return ""
    slope = _slope(words)
    boxes = sorted((_upright(w, slope) for w in words), key=lambda b: b["middle"])
    height = median(b["height"] for b in boxes) or 1
    lines = [[boxes[0]]]
    for box in boxes[1:]:
        line = lines[-1]
        middle, tall = (sum(b[key] for b in line) / len(line) for key in ("middle", "height"))
        # Half a line apart. Large print needs the larger allowance, and a lone "x" must not shrink it.
        if box["middle"] - middle < max(height, (box["height"] + tall) / 2) / 2:
            line.append(box)
        else:
            lines.append([box])
    return "\n".join(_join(line, height) for line in lines)


def _join(line: list[dict], height: float) -> str:
    """Two spaces mark a gap wide enough to be a column."""
    line.sort(key=lambda b: b["left"])
    text = line[0]["text"]
    for before, box in zip(line, line[1:]):
        text += ("  " if box["left"] - before["right"] > 1.5 * height else " ") + box["text"]
    return text
