import math

from slotfill.lines import to_text


def word(text, x, y, width=40, height=20, degrees=0.0):
    """A word box whose top left corner is at x, y before the page is turned."""
    turn = math.radians(degrees)
    corners = [(x, y), (x + width, y), (x + width, y + height), (x, y + height)]
    turned = [(a * math.cos(turn) - b * math.sin(turn), a * math.sin(turn) + b * math.cos(turn)) for a, b in corners]
    return {"text": text, "quad": {f"{axis}{n}": p[i] for n, p in enumerate(turned, 1) for i, axis in enumerate("xy")}}


def test_words_come_out_in_reading_order_whatever_order_they_arrive_in():
    words = [word("TOTAL", 0, 100), word("TEH", 25, 0, 20), word("5,000", 300, 2), word("5,000", 300, 98), word("ES", 0, 1, 20)]
    assert to_text(words) == "ES TEH  5,000\nTOTAL  5,000"


def test_a_wide_gap_is_two_spaces_and_a_narrow_gap_is_one():
    assert to_text([word("A", 0, 0, 20), word("B", 30, 0, 20), word("C", 200, 0, 20)]) == "A B  C"


def test_close_lines_stay_apart():
    assert to_text([word("A", 0, 0), word("B", 100, 22), word("C", 0, 22)]) == "A\nC  B"


def test_large_print_stays_on_one_line_although_its_boxes_sit_unevenly():
    small = [word("A", 0, y) for y in (0, 30, 60, 90)]
    assert to_text([*small, word("TOTAL", 0, 130, 200, 60), word("9,000", 400, 145, 150, 60)]).endswith("\nTOTAL  9,000")


def test_a_small_letter_sitting_low_stays_on_its_line():
    assert to_text([word("3", 0, 0), word("x", 60, 9, 10, 10), word("Tea", 120, 0)]) == "3 x  Tea"


def test_a_turned_photo_reads_the_same():
    words = [("A", 0, 0), ("1", 500, 0), ("B", 0, 30), ("2", 500, 30), ("C", 0, 60), ("3", 500, 60)]
    for degrees in (-5, 5):
        assert to_text([word(*w, degrees=degrees) for w in words]) == "A  1\nB  2\nC  3"


def test_no_words_is_empty_text():
    assert to_text([]) == ""
