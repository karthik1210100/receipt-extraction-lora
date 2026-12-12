from collections import Counter

import pytest

from evals import store
from slotfill.metrics import import_problems
from slotfill.prompt import EXAMPLES, full, messages
from slotfill.schema import dump, is_record, parse

RECEIPTS = store.load_receipts()


def test_the_committed_receipts_are_complete_and_every_label_is_a_valid_record():
    splits = [r["split"] for r in RECEIPTS.values()]
    # The README, the design document and the demo page repeat these sizes.
    assert Counter(splits) == {"train": 662, "dev": 80, "copy": 58, "heldout": 200}
    assert all(is_record(r["label"]) and parse(dump(r["label"])) == r["label"] for r in RECEIPTS.values())


def test_heldout_is_cords_own_validation_and_test_splits():
    assert all((r["split"] == "heldout") == r["id"].startswith(("validation", "test")) for r in RECEIPTS.values())


def test_smaller_training_sets_sit_inside_larger_ones():
    small, large = store.training_set(RECEIPTS, 100), store.training_set(RECEIPTS, 400)
    assert small == large[:100]
    assert {r["split"] for r in store.training_set(RECEIPTS)} == {"train"}


def test_the_leaky_set_adds_the_copies_and_still_no_heldout_rows():
    assert {r["split"] for r in store.training_set(RECEIPTS, leaky=True)} == {"train", "copy"}


def test_prompt_examples_come_from_training_receipts():
    assert {RECEIPTS[name]["split"] for name in EXAMPLES} == {"train"}
    assert all(RECEIPTS[name]["text"] in full(RECEIPTS) for name in EXAMPLES)


def test_the_short_prompt_has_no_system_message():
    assert [m["role"] for m in messages("TOTAL 1")] == ["user"]
    assert [m["role"] for m in messages("TOTAL 1", "rules")] == ["system", "user"]


def test_most_labels_pass_the_import_check():
    labels = [r["label"] for r in store.training_set(RECEIPTS)]
    assert sum(not import_problems(label) for label in labels) / len(labels) > 0.9


def test_a_stopped_run_goes_on_where_it_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RESULTS", tmp_path)
    store.Store("toy", "dev").add("train-000", {"output": "{}"})
    again = store.Store("toy", "dev")
    assert again.done == {"train-000": {"id": "train-000", "output": "{}"}}


@pytest.mark.parametrize("size", [0, 10_000])
def test_an_impossible_training_size_is_refused(size):
    with pytest.raises(ValueError):
        store.training_set(RECEIPTS, size)
