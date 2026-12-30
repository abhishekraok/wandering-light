from itertools import product

import pytest

from experiments.traced_fragments.merge_updates import _equivalent, merge_updates
from experiments.traced_fragments.prefix_updates import PrefixPlan, PrefixUpdate


def unexpected(_):
    pytest.fail("A rejected proposal should not query the teacher")


def test_preserves_a_locally_constant_rule_and_checks_mixed_inputs():
    def ask(rows):
        return (max(0, h[-1]) for h in rows)

    left = PrefixPlan([-2, -1], [(-2, -1, -2)]).learn([0, 0, 0], ask)
    right = PrefixPlan([1, 2], [(1, 2, 1)]).learn([1, 2, 1], ask)
    assert left.operation == "input/max"
    assert right.operation == "last"
    old = left.values.copy(), right.values.copy()
    queries = []

    def record(rows):
        queries.append(rows)
        return ask(rows)

    rule = merge_updates(left, right, record, seed=42)
    assert rule.operation == "last"
    assert rule.run((1, -2, 2, -1)) == (1, 0, 2, 0)
    assert rule.run((1, 3)) is None
    assert (left.values, right.values) == old
    assert len(queries) == 1
    pairs = queries[0][::2]
    assert [a for a, b in pairs] == [-2, -1, 1, 2]
    assert all(a * b < 0 for a, b in pairs)
    assert queries[0][1::2] == [(b,) * 16 + (a,) * 16 for a, b in pairs]
    for old_rule in (left, right):
        for h in product(old_rule.values, repeat=4):
            assert rule.run(h) == old_rule.run(h)


@pytest.mark.parametrize(
    ("left", "right", "operation"),
    [
        (PrefixUpdate("last", {1: 0}), PrefixUpdate("sum", {2: 0}), "input/max"),
        (PrefixUpdate("first", {1: ()}), PrefixUpdate("back", {2: ()}), "input/max"),
        (PrefixUpdate("first", {1: 0}), PrefixUpdate("sum", {2: 2}), "sum"),
        (
            PrefixUpdate("join", {1: (1,), 2: (1, 1)}),
            PrefixUpdate("back", {3: (1,), 4: (2,)}),
            "back",
        ),
        (PrefixUpdate("back", {1: (1,)}), PrefixUpdate("join", {2: (1, 1)}), "join"),
    ],
)
def test_compatible_aliases(left, right, operation):
    target = PrefixUpdate(operation, left.values | right.values)
    assert (
        merge_updates(left, right, lambda rows: [target.run(h)[-1] for h in rows])
        == target
    )


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (PrefixUpdate("first", {1: 0}), PrefixUpdate("last", {2: 1})),
        (PrefixUpdate("join", {1: (1,)}), PrefixUpdate("join", {2: (2,)})),
        (
            PrefixUpdate("join", {1: (1,), 2: (2,)}),
            PrefixUpdate("back", {3: (1,), 4: (2,)}),
        ),
        (PrefixUpdate("first", {1: 1, 2: 2}), PrefixUpdate("last", {3: 1, 4: 2})),
        (PrefixUpdate("sum", {1: 1}), PrefixUpdate("last", {2: ()})),
        (PrefixUpdate("sum", {1: 1}), PrefixUpdate("back", {2: 1})),
    ],
)
def test_incompatible_or_ambiguous(left, right):
    assert merge_updates(left, right, unexpected) is None


def test_invalid_alphabets():
    rule = PrefixUpdate("last", {1: 1})
    for other in ({}, {1: 1, 2: 2}):
        with pytest.raises(ValueError, match="disjoint"):
            merge_updates(rule, PrefixUpdate("last", other), unexpected)


def test_refusals_and_limits_of_finite_checks():
    left = PrefixUpdate("sum", {1: 1})
    right = PrefixUpdate("sum", {2: 2})
    with pytest.raises(ValueError):
        merge_updates(left, right, lambda rows: [])
    for bad in (None, 0, 48.0):
        assert (
            merge_updates(
                left,
                right,
                lambda rows, bad=bad: [sum(h) if len(h) == 2 else bad for h in rows],
            )
            is None
        )

    def teacher(h):
        return sum(h) + (h == (1, 2, 1))

    result = merge_updates(left, right, lambda rows: map(teacher, rows))
    assert result.run((1, 2, 1))[-1] != teacher((1, 2, 1))


@pytest.mark.parametrize(
    ("pool", "extra"),
    [
        ((-1, 0, 1), ("sum",)),
        (((), (1,), (1, 1), (2,)), ("join", "back")),
    ],
)
def test_equivalence_against_short_streams(pool, extra):
    for data in product(pool, repeat=3):
        table = dict(enumerate(data))
        outputs = {}
        for op in ("input/max", "input/min", "first", "last", *extra):
            rule = PrefixUpdate(op, table)
            outputs[op] = [rule.run(x) for x in product(table, repeat=3)]
        for a, b in product(outputs, repeat=2):
            assert _equivalent(a, b, table.values()) == (outputs[a] == outputs[b])
