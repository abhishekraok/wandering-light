from itertools import combinations
from random import Random

import pytest

from experiments.shared_answers import Link, Plan, _schedule, challenges, learn


def test_design_spreads_lengths_and_keeps_tie_order():
    rows = [(2,), (9, -5), (1, 1, 2), (7,), (7,), (-7,), (1, 2)]
    assert challenges(rows, 5) == [(7,), (1, 1, 2), (9, -5), (-7,), (1, 2)]
    assert challenges(["x", "z", "", "zzzz", "ab"], 3) == ["", "zzzz", "z"]
    assert challenges(rows, 0) == []
    assert challenges([(1,)], 4) == [(1,)]
    with pytest.raises(ValueError, match="negative"):
        challenges([], -1)


def _covers(edges, seeds):
    seen = set(seeds)
    for _ in edges:
        seen |= {j for i in seen for j in edges[i]}
    return len(seen) == len(edges)


def test_minimum_calls_against_exhaustive_search():
    rng = Random(1241)
    for n in range(1, 9):
        for _ in range(32):
            p = rng.uniform(0, 0.65)
            graph = [
                {j: "inc" for j in range(n) if j != i and rng.random() < p}
                for i in range(n)
            ]
            direct = {
                i: Link("input", ("length",)) for i in range(n) if rng.random() < 0.18
            }
            plan = _schedule(graph, direct)
            optimal = next(
                k
                for k in range(n + 1)
                if any(
                    _covers(graph, set(direct).union(seeds))
                    for seeds in combinations(range(n), k)
                )
            )
            ready = set(range(n)) - plan.keys()
            assert len(ready) == optimal
            for j, (i, steps) in plan.items():
                if j in direct:
                    assert direct[j] == plan[j]
                else:
                    assert i in ready
                    assert steps == (graph[i][j],)
                ready.add(j)
            assert ready == set(range(n))


def test_reuse_in_both_directions_and_fallback_on_refusal():
    rows = [(i, 4) for i in range(6)]
    a = [13, 27, 19, 4, 31, 71]
    plan = learn(rows, [[v * v for v in a], a, [v + 1 for v in a]], screen=4)
    assert dict(plan.order) == {0: Link(1, ("square",)), 1: None, 2: Link(1, ("inc",))}
    called = []

    def call(j, batch):
        called.append((j, batch))
        if j == 1:
            return [3, None]
        return [22] if j == 0 else [None]

    xs = [(1,), (2,)]
    result, extra = plan.run(xs, call)
    assert result == [[9, 22], [3, None], [4, None]]
    assert extra == 2
    assert called[0] == (1, xs)
    assert sorted(called[1:]) == [(0, [(2,)]), (2, [(2,)])]


def test_validate_each_edge_before_using_it():
    xs = [(2,), (5,), (7,), (3,)]
    y = [19, 23, 29, 37]
    plan = learn(xs, [y, [20, 24, 30, None], [20, 24, 30, 48], [4] * 4], screen=3)
    assert all(link is None for _, link in plan.order)


def test_use_raw_input_and_text_codes():
    words = ["x", "pqr", "t", "ac"]
    plan = learn(
        words, [[-len(x) for x in words], [ord(x[0]) for x in words]], screen=3
    )
    assert dict(plan.order)[0] == Link("codes", ("length", "neg"))
    assert dict(plan.order)[1] == Link("codes", ("first",))
    assert plan.run(["ok", ""], lambda j, x: [None] * len(x)) == (
        [[-2, 0], [111, None]],
        1,
    )


def test_known_contract_can_refuse_and_retry_before_another_use():
    plan = Plan(((0, None), (1, Link(0, ("square",))), (2, Link(1, ("dec",)))))

    def lookup(j, rows):
        if j == 0:
            return [4, 15]
        assert rows == [(19,)]
        return [None] if j == 1 else [3]

    assert plan.run([(0,), (19,)], lookup, allowed=lambda j, v: v < 100) == (
        [[4, 15], [16, None], [15, 3]],
        2,
    )


def test_address_a_coincidence_with_a_challenge():
    xs = ["a", "bc", "aaa", "ac"]
    cols = [["x", "yz", "ac", "z"], ["x", "yz", "ac", "zz"]]
    assert dict(learn(xs[:3], [c[:3] for c in cols], screen=2).order)[1] == Link(
        0, ("identity",)
    )
    checked = learn(xs, cols, screen=2)
    assert all(link is None for _, link in checked.order)


def test_reject_unusable_columns():
    with pytest.raises(ValueError, match="validation"):
        learn([(1,)], [[1]], screen=1)
    with pytest.raises(ValueError, match="unequal"):
        learn(["a", "b", "c"], [[1]], screen=2)
    with pytest.raises(ValueError, match="integers or strings"):
        learn(["a", "b", "c"], [[1, "2", 3]], screen=2)
    with pytest.raises(ValueError, match="one answer"):
        Plan(((0, None),)).run(["a", "b"], lambda j, x: [1])
