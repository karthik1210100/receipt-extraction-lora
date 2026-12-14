import pytest

from evals.report import p95, prompt_to_ship, recommend, replace_block

PASS = {"schema": True, "fields": True, "cost": True, "speed": True, "import": True}


def test_the_adapter_ships_only_when_the_first_four_gates_pass():
    assert recommend(PASS) == "adapter"
    assert recommend({**PASS, "import": False}) == "adapter"
    for gate in ("schema", "fields", "cost", "speed"):
        assert recommend({**PASS, gate: False}) == "prompt"


def test_p95_is_a_real_measurement_and_not_an_average_of_two():
    assert p95(range(1, 101)) == 95
    assert p95([3]) == 3


def test_only_the_marked_block_is_replaced():
    page = "a\n<!-- results -->\nold\n<!-- /results -->\nb"
    assert replace_block(page, "new") == "a\n<!-- results -->\nnew\n<!-- /results -->\nb"


def prompted(valid=1.0, summary=0.98, item_f1=0.95):
    return {"valid": valid, "summary": summary, "item_f1": item_f1}


def test_the_cheapest_prompt_ships_only_if_it_is_valid_and_close_to_the_best():
    prices = {"large": 9.0, "small": 0.3}
    assert prompt_to_ship({"large": prompted(), "small": prompted(item_f1=0.935)}, prices) == "small"
    assert prompt_to_ship({"large": prompted(), "small": prompted(item_f1=0.92)}, prices) == "large"
    assert prompt_to_ship({"large": prompted(), "small": prompted(valid=0.98)}, prices) == "large"


def test_no_prompt_is_named_when_none_meets_the_rule():
    with pytest.raises(ValueError):
        prompt_to_ship({"large": prompted(valid=0.9)}, {"large": 9.0})


def test_filled_cells_leave_out_summary_fields_empty_in_both_label_and_answer():
    from evals.report import filled
    from slotfill.metrics import rates, score

    label = {"items": [], "subtotal": None, "discount": None, "service": None, "tax": None, "total": 5000}
    answer = {**label, "tax": 100}
    assert rates([score(label, answer)])["summary"] == pytest.approx(4 / 5)
    assert filled(rates([score(label, answer)])) == pytest.approx(1 / 2)


# Added after the review. These pin what the reviewer measured on the saved answers.

def test_no_accepted_record_contradicts_a_labelled_total():
    from evals.report import accepted_by_import

    for system in ("sonnet", "haiku", "adapter-enforced"):
        safe = accepted_by_import(system)
        assert safe["contradicts_label"] == 0
        assert safe["label_has_no_total"] == safe["wrong_total"]


def test_new_shops_are_held_out_receipts_far_from_every_training_receipt():
    from evals.report import SHIPPED, difference, far_from_training, names_seen, receipts

    clean = [n for n, r in receipts().items() if r["split"] == "heldout" and not r["had_copy"]]
    far = far_from_training()
    assert len(far) == 73 and set(far) <= set(clean)
    assert sum(names_seen(n) >= 0.5 for n in clean) == 62
    gap, low, high = difference(SHIPPED, "haiku", "item_f1", keep=far.__contains__)
    assert [round(100 * x, 1) for x in (gap, low, high)] == [-9.6, -18.0, -1.6]


def test_thinking_was_on_although_the_cli_was_asked_to_switch_it_off():
    from evals.report import p95, seconds, thinking

    assert thinking("haiku")["receipts"] == 190 and thinking("sonnet")["receipts"] == 64
    assert thinking("haiku")["turns"] == thinking("sonnet")["turns"] == {2}
    assert round(p95(seconds("sonnet", without_thinking=True)), 1) == 3.3


def test_the_saved_answers_keep_their_gates_and_verdict():
    """The held-out run happened once. If scoring code changes its outcome, this should fail loudly."""
    from evals.report import gates, verdict

    assert {g["id"]: g["pass"] for g in gates()} == {"schema": True, "fields": False, "cost": False, "speed": True, "import": True}
    assert verdict() == "Ship the prompt, with Claude Sonnet 5.5"
