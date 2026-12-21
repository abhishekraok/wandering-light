import numpy as np
import pytest

from experiments.search_prices import ActionMoments, doubling_batches, prices


def test_doubling_schedule_consumes_only_the_current_batch():
    consumed = []

    def requests():
        for i in range(10):
            consumed.append(i)
            yield i

    schedule = doubling_batches(requests(), 8)
    assert next(schedule) == (0, [0, 1])
    assert consumed == [0, 1]
    assert list(schedule) == [(2, [2, 3]), (4, [4, 5, 6, 7]), (8, [8, 9])]
    assert list(doubling_batches([], 1)) == []
    assert list(doubling_batches(range(3), 1)) == [(0, [0]), (1, [1]), (2, [2])]


def test_prices_depend_on_the_query_and_a_frozen_snapshot_does_not_drift():
    # No executor or task type enters the update.
    learner = ActionMoments(("rotate", "flip", "stop"))
    left = np.array([1, 0])
    right = np.array([0, 1])
    for _ in range(20):
        learner.observe(left, ["rotate", "stop"])
        learner.observe(right, ["flip", "stop"])
    model = learner.estimate()
    size = learner.nbytes
    first = prices(model, left)
    second = prices(model, right)
    assert first[0] < first[1]
    assert second[1] < second[0]
    np.testing.assert_allclose(np.exp(-first / 2).sum(), 1)
    np.testing.assert_array_equal(prices(model, left, condition=0), prices(model))
    for _ in range(50):
        learner.observe(left, ["flip", "stop"])
    updated = prices(learner.estimate(), left)
    assert updated[0] > updated[1]
    np.testing.assert_array_equal(prices(model, left), first)
    assert learner.nbytes == size


def test_only_actions_in_the_vocabulary_contribute():
    stats = ActionMoments(iter(("a", "b")))
    stats.observe([0], ["outside"])
    np.testing.assert_allclose(prices(stats.estimate()), 2 * np.log(2))
    stats.observe([1], ["a", "a", "b"])
    model = stats.estimate()
    np.testing.assert_allclose(model["center"], [1])
    np.testing.assert_allclose(np.exp(model["prior"]), [0.6, 0.4])


def test_incompatible_training_data_cannot_silently_broadcast():
    with pytest.raises(ValueError, match="distinct"):
        ActionMoments(["a", "a"])
    stats = ActionMoments(["a", "b"])
    stats.observe([0, 0], ["a"])
    with pytest.raises(ValueError, match="feature vector"):
        stats.observe([0], ["b"])
    with pytest.raises(ValueError, match="feature vector"):
        stats.observe([[1], [2]], ["b"])
