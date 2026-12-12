import random

from evals.build import assign, similarity


def receipt(number, total):
    return f"1 NASI GORENG {number * 7919}  {total}\nTOTAL  {total}"


def test_similarity_ignores_case_and_spacing_and_sees_different_receipts():
    assert similarity("ES TEH  5,000\nTOTAL", "es teh 5,000 total") == 1
    assert similarity("ES TEH  5,000", "AYAM BAKAR  21,500") < 0.1


def test_copies_of_heldout_receipts_leave_the_training_pool():
    texts = {f"train-{n:03d}": receipt(n, 10_000 + 37 * n) for n in range(30)}
    texts["test-000"] = texts["train-004"]
    texts["test-001"] = "SOMETHING ELSE  1,000"
    splits, copied = assign(texts, dev_size=5)
    assert splits["train-004"] == "copy"
    assert splits["test-000"] == splits["test-001"] == "heldout"
    assert copied == {"test-000"}


def test_development_receipts_have_no_copy_in_training_and_the_draw_is_repeatable():
    texts = {f"train-{n:03d}": receipt(n, 10_000 + 37 * n) for n in range(30)} | {"test-000": "X 1"}
    texts["train-030"] = texts["train-001"]
    splits, _ = assign(texts, dev_size=10)
    assert sum(s == "dev" for s in splits.values()) == 10
    assert splits["train-001"] == splits["train-030"] == "train"
    shuffled = list(texts.items())
    random.Random(1).shuffle(shuffled)
    assert assign(dict(shuffled), dev_size=10)[0] == splits
