import numpy as np
import pytest

from src.sampler import TokenBudgetBatchSampler

BUDGET = 512


@pytest.fixture
def lengths():
    rng = np.random.default_rng(0)
    return rng.integers(3, 120, size=5000), rng.integers(3, 120, size=5000)


def make(lengths, seed=42, bucket=1000):
    src, tgt = lengths
    return TokenBudgetBatchSampler(src, tgt, BUDGET, bucket, seed)


def test_every_position_exactly_once(lengths):
    flat = [i for b in make(lengths) for i in b]
    assert sorted(flat) == list(range(len(lengths[0])))


def test_budget_respected(lengths):
    src, tgt = lengths
    for b in make(lengths):
        assert len(b) * (src[b].max() + tgt[b].max() + 2) <= BUDGET


def test_deterministic_for_same_seed_and_epoch(lengths):
    assert list(make(lengths)) == list(make(lengths))


def test_new_epoch_gives_new_order(lengths):
    s = make(lengths)
    first = list(s)
    s.set_epoch(1)
    assert list(s) != first


def test_len_matches_iteration_in_every_epoch(lengths):
    s = make(lengths)
    for epoch in range(3):
        s.set_epoch(epoch)
        assert len(s) == len(list(s))


def test_seed_and_epoch_streams_do_not_collide(lengths):
    a = make(lengths, seed=1)
    a.set_epoch(0)
    b = make(lengths, seed=0)
    b.set_epoch(1)
    assert list(a) != list(b)


def test_oversized_sample_raises():
    with pytest.raises(ValueError):
        TokenBudgetBatchSampler([600], [10], BUDGET, 10, 0)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        TokenBudgetBatchSampler([5, 6], [5], BUDGET, 10, 0)