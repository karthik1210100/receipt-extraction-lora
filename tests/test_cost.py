import pytest

from evals.cost import GPU_HOURLY, HOURS_IN_MONTH, always_on, break_even, busy_only, capacity, claude


def answer(cached, rest, output):
    usage = {"input_tokens": 2, "cache_creation_input_tokens": rest - 2, "cache_read_input_tokens": cached, "output_tokens": output}
    return {"model": "claude-haiku-5-5", "usage": usage}


def test_claude_reads_the_fixed_prompt_from_the_cache_and_pays_full_price_for_the_rest():
    answers = [answer(3000, 400, 200)]
    assert claude(answers) == pytest.approx(1000 * (3000 * 0.01 + 400 * 0.10 + 200 * 0.50) / 1e6)


def test_a_call_that_missed_the_cache_is_priced_as_if_it_had_hit():
    assert claude([answer(3000, 400, 200), answer(0, 3400, 200)]) == pytest.approx(claude([answer(3000, 400, 200)]))


def test_without_the_cache_every_input_token_has_the_full_price():
    assert claude([answer(3000, 400, 200)], cached=False) == pytest.approx(1000 * (3400 * 0.10 + 200 * 0.50) / 1e6)


def test_an_always_on_gpu_gets_cheaper_per_document_with_volume():
    assert always_on(40_000) == pytest.approx(GPU_HOURLY * HOURS_IN_MONTH / 40)
    assert always_on(80_000) == always_on(40_000) / 2


def test_a_gpu_rented_only_while_busy_costs_the_same_at_any_volume():
    assert busy_only(seconds=3.6) == pytest.approx(GPU_HOURLY)


def test_break_even_is_where_both_cost_the_same():
    volume = break_even(0.5)
    assert always_on(volume) == pytest.approx(0.5)


def test_capacity_is_a_month_of_back_to_back_documents():
    assert capacity(seconds=1) == HOURS_IN_MONTH * 3600
