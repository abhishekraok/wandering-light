from itertools import product

import pytest

from experiments.traced_fragments.prefix_updates import PrefixPlan


def replies(fn, histories):
    return [fn(h[:j]) for h in histories for j in range(1, len(h) + 1)]


@pytest.mark.parametrize(
    ("op", "fn"),
    [
        ("input/max", lambda h: -max(h)),
        ("input/min", lambda h: (min(h),)),
        ("first", lambda h: h[0]),
        ("last", lambda h: (h[-1],)),
        ("sum", lambda h: sum(x * x for x in h)),
        ("join", lambda h: tuple(x for x in h if x)),
        ("back", lambda h: tuple(x for x in reversed(h) if x)),
    ],
)
def test_updates_and_cursors(op, fn):
    symbols = (-2, 0, 1, 3)
    histories = [(0, 1, -2, 0, 1), (1, 0, 3, -2), (), (-2, 1, 3, 0)]
    plan = PrefixPlan(symbols, histories)
    rule = plan.learn(replies(fn, histories), lambda batch: map(fn, batch))
    assert rule.operation == op
    assert rule.run(()) == ()
    for h in product(symbols, repeat=4):
        expected = replies(fn, [h])
        assert rule.run(iter(h)) == rule.run(h) == rule.run(list(h)) == tuple(expected)
        assert rule._known_final(h) == expected[-1]
        state = rule.start(h[0])
        for i, x in enumerate(h[1:], start=1):
            state = rule.step(state, x)
            assert state[0] == expected[i]
    assert rule.start(7) is None
    assert rule.run((1, 7, 0)) is None
    assert rule.run([3, 2, -2]) is None  # 2 may be hidden by the current selection.

    def stream():
        yield 3
        yield 2
        pytest.fail("Should stop at the first unseen item")

    assert rule.run(stream()) is None
    assert rule.step(None, 1) is None


def test_earlier_outputs_teach_missing_singletons_and_checks_reverse_the_pair():
    calls = []

    def ask(batch):
        calls.append(batch)
        return [sum(h) for h in batch]

    plan = PrefixPlan(range(4), [(2, 0, 1, 2)], seed=11)
    rule = plan.learn([2, 2, 3, 5], ask)
    assert rule.values == {x: x for x in range(4)}
    singletons, tests = calls
    assert singletons == [(3,)]
    for a, pair, block in zip(range(4), tests[::2], tests[1::2], strict=True):
        assert pair[0] == a
        assert pair[1] not in (0, a)
        assert block == (pair[1],) * 16 + (a,) * 16
    assert plan.learn([2, 2, 3, 5], ask) == rule
    assert calls[:2] == calls[2:]


def test_short_pairs_alone_would_approve_a_bad_rule():
    def teacher(h):
        return sum(h) if len(h) < 16 else -1

    rows = [(1, 2, 3, 1)]
    plan = PrefixPlan(range(1, 4), rows)
    assert plan.learn(replies(teacher, rows), lambda batch: map(teacher, batch)) is None


def test_inconsistent_or_unsupported_observations_skip_all_queries():
    def reject(_batch):
        pytest.fail("No viable rule")

    plan = PrefixPlan("ab", ["ab", "ab"])
    assert plan.learn([1, 2, 1, 3], reject) is None
    assert plan.learn([1, None, 1, 3], reject) is None
    assert plan.learn([(), 2, (), 2], reject) is None
    assert plan.learn([True] * 4, reject) is None
    with pytest.raises(ValueError, match="one answer"):
        plan.learn([1, 2], reject)
    with pytest.raises(ValueError, match="alphabet"):
        PrefixPlan("ab", ["bc"])
    with pytest.raises(ValueError, match="nonempty"):
        PrefixPlan("ab", [""])


def test_declines_missing_or_malformed_teacher_replies():
    plan = PrefixPlan("ab", ["a"])
    assert plan.learn([0], lambda batch: [None] * len(batch)) is None
    assert plan.learn([0], lambda batch: [False] * len(batch)) is None
    with pytest.raises(ValueError, match="zip"):
        plan.learn([0], lambda _batch: [])
    plan = PrefixPlan("a", ["aa"])
    assert plan.learn([0, 0], lambda batch: [None] * len(batch)) is None
    assert plan.learn([0, 0], lambda batch: [0] * len(batch)).run("aaa") == (0, 0, 0)


def test_finite_checks_can_miss_an_exception():
    def teacher(h):
        return sum(h) if h != (1, 2, 1) else 0

    rows = [(1, 1, 2, 1), (2, 1, 2)]
    rule = PrefixPlan([1, 2], rows).learn(
        replies(teacher, rows), lambda batch: map(teacher, batch)
    )
    assert rule.run((1, 2, 1))[-1] != teacher((1, 2, 1))
