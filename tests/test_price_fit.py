from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.price_fit import _preconditioner, fit_weights
from experiments.traced_fragments import policy


def test_initial_curvature_matches_direct_solve():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(8, 5))
    p = np.array([0.02, 0.02, 0.15, 0.81])
    g = rng.normal(size=(5, 4))
    gram = x.T @ x
    values, axes = np.linalg.eigh(gram)
    actual = axes @ _preconditioner(values, p, 0.1)(axes.T @ g)
    hessian = np.kron(gram, np.diag(p) - np.outer(p, p)) + 0.1 * np.eye(g.size)
    np.testing.assert_allclose(actual.ravel(), np.linalg.solve(hessian, g.ravel()))


def test_price_fit_handles_rare_actions_and_redundant_features():
    rng = np.random.default_rng(8)
    x = rng.normal(size=(64, 8))
    x[:, 2] = x[:, 0]
    x[:, 3] = 0
    y = rng.poisson([1.4, 0.2, 0.05, 0], (len(x), 4)).astype(float)
    prior = np.log((1 + y.sum(0)) / (y.shape[1] + y.sum()))
    w = fit_weights(x, y, prior, 4)
    scores = prior + x @ w
    p = np.exp(scores - np.logaddexp.reduce(scores, axis=1, keepdims=True))
    gradient = x.T @ (y.sum(1, keepdims=True) * p - y) + 4 * w
    np.testing.assert_allclose(gradient, 0, atol=1e-6)


def test_no_action_counts_leave_the_prior_alone():
    x = np.arange(15.0).reshape(5, 3)
    y = np.zeros((len(x), 2))
    prior = np.log([0.5, 0.5])
    np.testing.assert_array_equal(fit_weights(x, y, prior, 1), np.zeros((3, 2)))
    with pytest.raises(ValueError, match="positive regularization"):
        fit_weights(x, y, prior, 0)


def test_price_optimizer_preserves_the_model_format_and_predictions():
    words = policy.vocabulary()[:8]
    rows = [
        (
            SimpleNamespace(inputs=(str(a), str(a + 1)), outputs=(str(b), str(b + 1))),
            Counter(actions),
        )
        for a, b, actions in [
            (1, 1, ["0", "1"]),
            (3, 4, ["1"]),
            (-1, 4, ["2", "2"]),
            (0, -2, ["-1"]),
        ]
    ]
    old = policy.fit(rows, words, 16)
    new = policy.fit_pcg(rows, words, 16)
    assert old.keys() == new.keys()
    for key in new:
        np.testing.assert_allclose(new[key], old[key], atol=1e-5)
    for task, _ in rows:
        frozen = policy.Policy(words, old, strength=1, condition=1)
        fitted = policy.Policy(words, new, strength=1, condition=1)
        assert frozen(task.inputs, task.outputs) == fitted(task.inputs, task.outputs)
