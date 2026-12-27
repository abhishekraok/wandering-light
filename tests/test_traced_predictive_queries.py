import pytest

from experiments.traced_fragments.predictive import Basis, identify
from experiments.traced_fragments.predictive_queries import plan_queries


def test_square_of_sum_asks_for_one_value_per_symbol():
    def answers(rows):
        return [sum(r) ** 2 for r in rows]

    train = [0, 1, -1, 2, -2]
    prefixes = [(x,) for x in train]
    basis = identify(answers, prefixes, [(), *prefixes])
    plan = plan_queries(basis, train, basis.responses(answers, train), numeric=True)
    assert plan.contexts == (((), ()),)
    asked = []

    def count(rows):
        asked.extend(rows)
        return answers(rows)

    fresh = [27, -14, 9]
    predicted = plan.responses(count, fresh)
    assert asked == [(27,), (-14,), (9,)]
    assert predicted == basis.responses(answers, fresh)
    assert basis.compile(fresh, predicted).run(fresh) == (729, 169, 484)
    assert plan.responses(lambda rows: [None] * len(rows), fresh) is None
    with pytest.raises(ValueError, match="integer symbols"):
        plan.responses(answers, ["x"])


def test_no_query_is_needed_for_a_linear_update():
    def answers(rows):
        return [sum(r) for r in rows]

    basis = identify(answers, [(0,), (1,)], [(), (1,)])
    xs = [0, 1, 2, 3]
    plan = plan_queries(basis, xs, basis.responses(answers, xs), numeric=True)
    assert not plan.contexts
    assert plan.responses(pytest.fail, [-3, 4]) == basis.responses(answers, [-3, 4])


def test_text_symbols_without_numeric_encoding():
    def count(rows):
        return [sum(s.isupper() for s in r) for r in rows]

    xs = ["a", "b", "A"]
    basis = identify(count, [("a",), ("A",)], [(), ("B",)])
    plan = plan_queries(basis, xs, basis.responses(count, xs))
    fresh = ["z", "Y", "Z"]
    assert plan.contexts == (((), ()),)
    assert plan.responses(count, fresh) == basis.responses(count, fresh)
    assert basis.compile(fresh, plan.responses(count, fresh)).run(fresh) == (0, 1, 2)


def test_fractional_response_and_unseen_exception():
    basis = Basis(((0,),), ((),), ((1,),))
    xs = [0, 2, 4]
    plan = plan_queries(basis, xs, [(0, 2, 4), (0, 1, 2)])
    assert plan.responses(lambda rows: [1], [1]) is None
    assert plan.responses(lambda rows: [6], [6]) == ((6,), (3,))
    assert plan_queries(basis, xs, None) is None
    assert plan_queries(basis, xs, [(0, 2, 4), None]) is None
    with pytest.raises(ValueError, match="number of response columns"):
        plan_queries(basis, xs, [(0, 2, 4)])

    with pytest.raises(ValueError, match="one response per symbol"):
        plan_queries(basis, xs, [(0, 2), (0, 1, 2)])
    with pytest.raises(ValueError, match="integer responses"):
        plan_queries(basis, xs, [(0, 2, 4), (0, True, 2)])

    def answers(rows):
        return [sum(x if x < 5 else 0 for x in row) for row in rows]

    # Integral extrapolation can be wrong when the new symbol behaves differently.
    basis = identify(answers, [(0,), (2,)], [(), (2,)])
    plan = plan_queries(basis, xs, basis.responses(answers, xs), numeric=True)
    assert plan.responses(answers, [7]) != basis.responses(answers, [7])
