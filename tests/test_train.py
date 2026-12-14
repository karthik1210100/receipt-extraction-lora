import pytest

torch = pytest.importorskip("torch")  # CI installs only pytest; the trainer needs torch

from evals.train import pieces


def example(length):
    return list(range(length)), 1


def test_short_batches_stay_whole():
    batch = [example(100)] * 8
    assert pieces(batch, budget=2048) == [batch]


def test_long_batches_split_so_each_piece_fits_the_budget():
    batch = [example(1100), *[example(150)] * 7]
    split = pieces(batch, budget=2048)
    assert sorted(len(ids) for piece in split for ids, _ in piece) == sorted(len(ids) for ids, _ in batch)
    assert all(len(piece) == 1 or len(piece) * max(len(ids) for ids, _ in piece) <= 2048 for piece in split)


def test_one_example_longer_than_the_budget_is_still_trained():
    assert pieces([example(3000)], budget=2048) == [[example(3000)]]
