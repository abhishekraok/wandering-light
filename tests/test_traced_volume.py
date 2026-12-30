import json

import numpy as np
import pytest

from experiments.traced_fragments.library import _invent
from experiments.traced_fragments.volume import forecast, growth
from experiments.traced_fragments.words import vocabulary


def test_growth_bounds_explicit_ordered_tree_counts():
    # Two distinct leaves, one unary word, and a binary word with ordered children.
    prices = [2, 3, 1, 3]
    t, intercept = growth([prices, np.multiply(prices, 10)], [0, 0, 1, 2])
    assert t[0] == pytest.approx(10 * t[1])
    assert intercept[0] == pytest.approx(intercept[1])
    v, w, u, b = np.exp(-t[0] * np.array(prices))
    z = np.exp(intercept[0])
    assert v + w + u * z + b * z * z == pytest.approx(z)
    counts = [0]
    for cost in range(1, 40):
        binary = sum(counts[i] * counts[cost - 3 - i] for i in range(cost - 2))
        counts.append(int(cost in (2, 3)) + counts[-1] + binary)
        if sum(counts):
            assert np.log(sum(counts)) <= t[0] * cost + intercept[0]


def test_many_identical_leaves_and_no_unary():
    t, log_z = growth([[2, 2]] * 2, [0, 2], [[1, 1], [9, 1]])
    np.testing.assert_allclose(t, np.log([2, 6]) / 2)
    np.testing.assert_allclose(log_z, np.log([1, 3]), atol=1e-13)
    t2, z2 = growth([[2] * 10], [0] * 9 + [2])
    assert t2[0] == pytest.approx(t[1])
    assert z2[0] == pytest.approx(log_z[1])


@pytest.mark.parametrize(
    ("prices", "arity", "counts"),
    [
        ([0, 2], [0, 2], 1),
        ([1.5, 2], [0, 2], 1),
        ([1, 2], [0, 3], 1),
        ([1, 2], [0, 2], [0, 1]),
        ([1, 2], [0, 2], [1, -1]),
        ([1, 2], [0, 1], 1),
    ],
)
def test_invalid_grammar(prices, arity, counts):
    with pytest.raises(ValueError):
        growth([prices], arity, counts)


def test_forecast_reprices_tied_calls_and_can_inline_them():
    base = {w.name: w for w in vocabulary()}
    words = [base["sum"], base["len"], base["div"]]
    pattern = ("div", ("sum", (0,)), ("len", (0,)))
    word = _invent((pattern, "l"), 0, base)
    entries = json.loads(json.dumps([{"pattern": pattern, "word": word}]))
    path = ["copy-0", "sum", "copy-0", "len", "div"]
    old = [[4, 6, 5]] * 2
    new = [[4, 6, 5, 4]] * 2
    effort = [10000, 10000]
    predicted = forecast(
        [path, [*path[:2], "copy-1", *path[3:]]],
        effort,
        [2, 2],
        words,
        old,
        new,
        target=entries,
    )
    # Both paths originally cost 21. Only the repeated argument saves 14.
    t, _ = growth([[4, 6, 5, 4, 3]], [1, 1, 2, 1, 0], [1, 1, 1, 1, 2])
    assert predicted[1] - predicted[0] == pytest.approx(7 * t[0])
    restored = forecast(
        [["copy-0", word.name]],
        np.exp(predicted[:1]),
        [2],
        words,
        new[:1],
        old[:1],
        source=entries,
    )
    assert restored[0] == pytest.approx(np.log(effort[0]))


def test_identity_and_repricing():
    words = [w for w in vocabulary() if w.name == "add"]
    path = ["copy-0", "copy-0", "add"]
    old = [[8], [8]]
    observed = [1000, 1000]
    np.testing.assert_allclose(
        forecast([path] * 2, observed, [1, 2], words, old, old), np.log(observed)
    )
    predicted = forecast([path] * 2, observed, [1, 2], words, old, [[3], [3]])

    # Leaves cost 3. With k inputs, t = 2 log(2 sqrt(k)) / (3 + price).
    def exact(price):
        t = np.log([4, 8]) / (3 + price)
        log_z = (np.log([1, 2]) + t * (price - 3)) / 2
        return t * (price + 6) + log_z

    np.testing.assert_allclose(predicted, np.log(observed) + (exact(3) - exact(8)) / 2)
    with pytest.raises(ValueError, match="positive reference"):
        forecast([path] * 2, [0, 1], [1, 2], words, old, old)
