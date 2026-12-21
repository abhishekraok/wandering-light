import numpy as np
import pytest

from experiments.search_prices import ActionMoments, prices
from experiments.typed_prices import TypedSearch
from wandering_light.common_functions import basic_fns
from wandering_light.typed_list import TypedList


def search(*ops):
    table = {f.name: f for f in basic_fns.functions}
    return TypedSearch([table[name] for name in ops])


def test_types_can_rule_out_an_action_before_execution():
    solver = search("inc", "int_to_float")
    x, y = TypedList([1, -2]), TypedList([1.0, -2.0])
    blind = solver.rules(float, [1, 1], bound=False)
    bound = solver.rules(float, [1, 1])
    assert solver.solve(x, y, blind, 1) == (None, 1)
    assert solver.solve(x, y, bound, 1) == (("int_to_float",), 1)
    assert solver.solve(y, x, solver.rules(int, [1, 1]), 10) == (None, 0)
    assert solver.solve(y, y, bound, 0) == ((), 0)


@pytest.mark.parametrize("bound", [False, True])
def test_weighted_search_delays_an_expensive_one_step_answer(bound):
    solver = search("double", "inc")
    x, y = TypedList([2]), TypedList([4])
    rules = solver.rules(int, [8, 2], bound=bound)
    assert solver.solve(x, y, rules, 2) == (("inc", "inc"), 2)
    assert solver.solve(x, y, solver.rules(int, [1, 1], bound=bound), 2) == (
        ("double",),
        1,
    )


def test_an_execution_failure_uses_an_attempt():
    solver = search("f_exp", "f_floor")
    x, y = TypedList([1000.0]), TypedList([1000])
    rules = solver.rules(int, [1, 1], bound=False)
    assert solver.solve(x, y, rules, 1) == (None, 1)
    assert solver.solve(x, y, rules, 2) == (("f_floor",), 2)


def test_learning_reuses_an_action_on_an_unseen_root():
    solver = search("inc", "double")
    a, b = TypedList([3, -1]), TypedList([6, -2])
    steps, _ = solver.solve(a, b, solver.rules(int, [1, 1]), 2)
    stats = ActionMoments(solver.names)
    stats.observe(solver.features(a, b), steps)
    x, y = TypedList([7]), TypedList([14])
    p = np.rint(prices(stats.estimate(), solver.features(x, y))).clip(1)
    assert solver.solve(x, y, solver.rules(int, p), 1) == (("double",), 1)


def test_relations_ignore_leaf_names_and_example_order_but_keep_equalities():
    solver = search("double", "inc")

    def encode(x, y):
        return solver.features(TypedList(x), TypedList(y), relational=True)

    row = encode([[2, 1], []], [[1], [2]])
    np.testing.assert_array_equal(row, encode([[], [8, -9]], [[8], [-9]]))
    assert not np.array_equal(row, encode([[2, 1], []], [[3], [2]]))
    with pytest.raises(ValueError, match="at least one"):
        solver.features(TypedList([], int), TypedList([], int), relational=True)
