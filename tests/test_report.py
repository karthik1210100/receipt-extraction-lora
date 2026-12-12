from evals.report import p95, recommend, replace_block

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
