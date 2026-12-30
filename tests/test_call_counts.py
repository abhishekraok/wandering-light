from itertools import product

import pytest

from experiments.call_counts import recover_counts


def test_separate_functions_that_only_appear_together():
    rows = [
        ({"a": 2, "b": 1}, {"add": 3, "reverse": 1}),
        ({"a": 1, "b": 2}, {"add": 3, "reverse": 2}),
    ]
    known = {"a": {"add": 1}, "b": {"add": 1, "reverse": 1}}
    assert recover_counts(iter(rows)) == known
    assert recover_counts(reversed(rows)) == known


def test_nonempty_changes_what_can_be_deduced():
    batch = ({"x": 1, "y": 1}, {"op": 2})
    assert recover_counts([batch]) == {"x": {"op": 1}, "y": {"op": 1}}
    assert not recover_counts([batch], nonempty=False)
    assert recover_counts([({"x": 1, "y": 0}, {})], nonempty=False) == {"x": {}}
    assert not recover_counts([])


def test_zero_counts_and_revisiting_earlier_batches():
    n = 2**86
    rows = [
        ({"x": 1, "y": n}, {"p": n + 1, "q": n}),
        ({"y": 1}, {"p": 1, "q": 1, "unused": 0}),
        ({"z": 1, "t": 1}, {"p": 1, "q": 1}),
    ]
    assert recover_counts(rows) == {"x": {"p": 1}, "y": {"p": 1, "q": 1}}


def test_detect_incompatible_observations_and_invalid_counts():
    for row in [
        ({}, {"p": 1}),
        ({"x": 2}, {"p": 3}),
        ({"x": 1}, {}),
        ({"x": -1}, {"p": 1}),
        ({"x": 1}, {"p": 1.5}),
        ({"x": True}, {"p": 1}),
    ]:
        with pytest.raises(ValueError):
            recover_counts([row])
    with pytest.raises(ValueError):
        recover_counts([({"x": 1}, {"p": 1}), ({"x": 1}, {"p": 2})])


@pytest.mark.parametrize("nonempty", [True, False])
def test_every_returned_assignment_is_forced(nonempty):
    for x, y, z in product(range(int(nonempty), 4), repeat=3):
        rows = [
            ({"x": 2, "y": 1}, {"op": 2 * x + y}),
            ({"y": 1, "z": 2}, {"op": y + 2 * z}),
        ]
        known = recover_counts(rows, nonempty=nonempty)
        for name, value in zip("xyz", [x, y, z], strict=True):
            if name in known:
                assert known[name] == ({"op": value} if value else {})
