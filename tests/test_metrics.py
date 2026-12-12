import pytest

from slotfill.metrics import bootstrap, import_problems, rates, score


def item(name, quantity=1, unit_price=None, line_price=1000, discount=None):
    return {"name": name, "quantity": quantity, "unit_price": unit_price, "discount": discount, "line_price": line_price}


def record(items=(), **values):
    empty = dict.fromkeys(("subtotal", "discount", "service", "tax", "total"))
    return {"items": list(items), **empty, **values}


LABEL = record([item("ES TEH"), item("NASI GORENG", line_price=20000)], subtotal=21000, tax=2100, total=23100)


def test_the_same_record_scores_full_marks():
    result = score(LABEL, LABEL)
    assert result["valid"] and result["exact"]
    assert all(result["summary"].values())
    assert result["items"] == {"right": 2, "predicted": 2, "labelled": 2}


def test_no_record_gets_nothing_right_not_even_empty_fields():
    result = score(LABEL, None)
    assert not result["valid"] and not result["exact"]
    assert not any(result["summary"].values())
    assert result["items"] == {"right": 0, "predicted": 0, "labelled": 2}


def test_a_null_label_is_right_only_when_the_answer_is_null():
    assert score(LABEL, LABEL)["summary"]["discount"]
    assert not score(LABEL, {**LABEL, "discount": 0})["summary"]["discount"]


def test_item_names_ignore_case_and_spacing_only():
    same = record([item("es  teh "), item("Nasi Goreng", line_price=20000)], subtotal=21000, tax=2100, total=23100)
    assert score(LABEL, same)["exact"]
    other = record([item("ES TEH MANIS"), LABEL["items"][1]])
    assert score(LABEL, other)["items"]["right"] == 1


def test_item_names_ignore_word_order_because_the_labels_sometimes_scramble_it():
    label = record([item("SPECTRA BREAST DISPOSABLE PADS")])
    assert score(label, record([item("SPECTRA DISPOSABLE BREAST PADS")]))["items"]["right"] == 1
    assert score(label, record([item("SPECTRA BREAST PADS")]))["items"]["right"] == 0


def test_an_item_with_one_wrong_number_is_wrong():
    wrong = record([item("ES TEH", quantity=2), LABEL["items"][1]])
    assert score(LABEL, wrong)["items"]["right"] == 1


def test_a_repeated_item_counts_once_per_copy():
    label = record([item("ROTI"), item("ROTI")])
    assert score(label, record([item("ROTI")]))["items"] == {"right": 1, "predicted": 1, "labelled": 2}
    assert score(record([item("ROTI")]), label)["items"]["right"] == 1


def test_item_order_matters_for_nothing():
    assert score(LABEL, {**LABEL, "items": LABEL["items"][::-1]})["exact"]


def test_rates_over_several_documents():
    result = rates([score(LABEL, LABEL), score(LABEL, None)])
    assert result["valid"] == 0.5
    assert result["exact"] == 0.5
    assert result["summary"] == 0.5
    assert result["item_f1"] == pytest.approx(2 * 2 / (2 + 4))
    # subtotal, tax and total are printed; discount and service are empty in the label.
    assert result["fields"]["tax"] == {"right": 1, "of": 2}
    assert result["fields"]["discount"] == {"right": 0, "of": 0}


def test_a_made_up_value_counts_against_a_field():
    result = rates([score(LABEL, {**LABEL, "discount": 500})])
    assert result["fields"]["discount"] == {"right": 0, "of": 1}


def test_the_bootstrap_is_repeatable_and_brackets_the_rate():
    scores = [score(LABEL, LABEL)] * 80 + [score(LABEL, None)] * 20
    low, high = bootstrap(scores, lambda s: rates(s)["exact"])
    assert (low, high) == bootstrap(scores, lambda s: rates(s)["exact"])
    assert low < 0.8 < high
    assert 0.1 < high - low < 0.25


def test_import_accepts_totals_that_add_up():
    assert import_problems(LABEL) == []
    assert import_problems(record([item("A")], total=1000)) == []


def test_import_refuses_totals_that_do_not():
    assert import_problems({**LABEL, "subtotal": 22000})
    assert import_problems({**LABEL, "total": 99999})
    assert import_problems({**LABEL, "total": None})
    assert import_problems(record([], total=1000))
    assert import_problems(None)


def test_import_checks_quantity_times_price():
    assert import_problems(record([item("A", 2, 500, 1000)], total=1000)) == []
    assert import_problems(record([item("A", 2, 600, 1000)], total=1000))


def test_import_accepts_tax_already_inside_the_prices():
    assert import_problems(record([item("A")], subtotal=1000, tax=91, total=1000)) == []


def test_import_allows_the_till_to_round():
    assert import_problems(record([item("A", line_price=10450)], subtotal=10450, total=10500)) == []


def test_import_takes_item_discounts_off_the_sum():
    assert import_problems(record([item("A", discount=300)], subtotal=700, total=700)) == []
