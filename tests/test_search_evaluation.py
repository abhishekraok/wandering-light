from itertools import product

import numpy as np
import pytest

from experiments.search_evaluation import Comparison, _pivotal, sample


def test_allocation_gives_more_weight_to_likely_disagreements():
    grades = [[1, 0, 1]] * 8 + [[1, 1, 1]] * 16
    work = np.ones_like(grades)
    p = sample(grades, work, 0.2, rng=np.random.default_rng(0)).probability
    assert p[0] > p[-1]
    assert p.mean() == pytest.approx(0.2)
    uniform = sample(grades, work, 0.2, rng=np.random.default_rng(0), uniform=True)
    assert np.all(uniform.probability == 0.2)


def test_both_budgets_and_ordered_prefixes_hold():
    rng = np.random.default_rng(0)
    y = rng.integers(2, size=(120, 6))
    c = rng.integers(10, size=y.shape) ** 4
    c[0] = 0
    for scores, costs in [(y, c), (y, c * 0), (y[:, :1], c[:, :1]), (y * 0, c)]:
        w = costs.mean(1)
        order = np.argsort(-w, kind="stable")
        for fraction in [0.01, 0.25, 0.75, 1.0]:
            draw = sample(scores, costs, fraction, rng=rng)
            p = draw.probability
            assert p.min() >= fraction / 4 and p.max() <= 1
            assert max(p.mean(), p @ w / max(1, w.sum())) == pytest.approx(fraction)
            if scores.shape[1] == 1 or not scores.any():
                np.testing.assert_allclose(p, fraction)
            mask = np.zeros_like(p)
            mask[draw.indices] = 1
            assert np.abs(np.cumsum((mask - p)[order])).max() < 1 + 1e-10
            assert abs((mask - p) @ w) <= w.max() + 1e-10
            assert np.all(np.diff(draw.indices) > 0)


@pytest.mark.parametrize("complement", [False, True])
def test_exact_inclusion_and_estimation_with_dependent_draws(complement):
    # Dyadic probabilities give exact enumeration on this grid. First pair
    # sums to 1.5, the carry and next to 1, and the last is rounded alone.
    p = np.array([0.75, 0.75, 0.5, 1, 0.25])
    if complement:
        p[:2] = 1 - p[:2]  # First pair sums to 0.5 instead.
    work = np.arange(len(p), 0, -1)
    y = np.array([[1, 0], [1, 1], [0, 0], [0, 1], [1, 0]])
    f = np.linspace(0, 1, len(p))
    masks, estimates = [], []

    class Grid:
        def __init__(self, coins):
            self.coins = coins

        def random(self, size):
            return self.coins

    for coins in product((0.125, 0.375, 0.625, 0.875), repeat=3):
        indices = _pivotal(p, work, Grid(coins))
        draw = Comparison(indices, p, f)
        masks.append(np.isin(np.arange(len(p)), indices))
        estimate = draw.estimate(y[indices])
        assert draw.estimate(y[indices, 0]) == pytest.approx(estimate[0])
        estimates.append(estimate)
    np.testing.assert_allclose(np.mean(masks, 0), p)
    np.testing.assert_allclose(np.mean(estimates, 0), y.mean(0))
    assert np.mean(np.diff(estimates, axis=1)) == pytest.approx(np.diff(y.mean(0))[0])


def test_noninteger_total_can_select_nothing():
    draw = sample([[1, 0]], [[1, 2]], 0.01, rng=np.random.default_rng(0))
    assert draw.indices.size == 0
    assert draw.estimate([]) == 0.5
    with pytest.raises(ValueError, match="row"):
        draw.estimate([[0, 1]])


def test_full_sample_agrees_with_grading_every_request():
    y = np.eye(5)
    draw = sample(y, y, 1, rng=np.random.default_rng(42))
    np.testing.assert_allclose(draw.estimate(1 - y), (1 - y).mean(0))
    with pytest.raises(ValueError, match="grades"):
        draw.estimate([1, 1, 1, 0, np.nan])


@pytest.mark.parametrize(
    ("grades", "work", "fraction", "message"),
    [
        ([], [], 1, "matrices"),
        ([[0, 1]], [[1]], 1, "matrices"),
        ([[0.5]], [[0]], 1, "binary"),
        ([[0]], [[-1]], 1, "nonnegative"),
        ([[0]], [[np.inf]], 1, "finite"),
        ([[1]], [[0]], 0, "fraction"),
        ([[0]], [[0]], 1.5, "fraction"),
    ],
)
def test_invalid_panel(grades, work, fraction, message):
    with pytest.raises(ValueError, match=message):
        sample(grades, work, fraction, rng=np.random.default_rng(0))
