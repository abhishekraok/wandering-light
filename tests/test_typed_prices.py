import numpy as np
import pytest

from experiments.search_prices import ActionMoments, prices
from experiments.typed_evidence import ItemHistory
from experiments.typed_prices import Cycles, TypedSearch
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


def test_observing_cycles_preserves_the_forward_queue_and_learns_from_failures():
    s = search("inc", "dec")
    counts = Cycles()
    rules = s.rules(int, [1, 1])
    for n in [1, 2]:
        args = (TypedList([n]), TypedList([20]), rules, 6)
        assert s.solve(*args, observe=counts) == s.solve(*args) == (None, 6)
    assert counts.inverses() == {0: 1, 1: 0}
    assert counts.inverses(0.6) == {}
    assert counts.trials[0, 0] and not counts.returns[0, 0]


def test_join_requires_a_verified_inverse_and_shares_a_single_call_cap():
    s = search("inc", "double", "half")
    prices = [1, 2, 2]
    rules = s.rules(int, prices)

    def solve(x, y, n):
        return s.solve(
            TypedList([x]),
            TypedList([y]),
            rules,
            n,
            costs=prices,
            inverses={1: 2},
            reverse_cap=2,
        )

    assert solve(4, 8, 2) == (None, 2)
    assert solve(4, 8, 3) == (("double",), 3)
    assert solve(3, 8, 3) == (None, 3)
    assert solve(3, 8, 4) == (("inc", "double"), 4)
    assert solve(3, 8, 2) == (None, 2)
    # Halving 9 gives 4, but doubling that predecessor gives 8.
    assert solve(4, 9, 2) == (None, 2)
    assert solve(4, 5, 1) == (("inc",), 1)
    assert solve(4, 4, 1) == ((), 0)
    assert s.solve(
        TypedList([2]),
        TypedList([8]),
        rules,
        6,
        costs=prices,
        inverses={1: 2},
        reverse_cap=4,
    ) == (("double", "double"), 6)


def test_backward_failures_consume_work_and_signed_zeros_do_not_merge():
    s = search("f_abs", "f_exp")
    values, limit = s._suffixes(
        TypedList([1.0]).search_key(), TypedList([1000.0]), [1, 1], {0: 1}, 2, 1
    )
    assert not values and limit == 1
    values, limit = s._suffixes(
        TypedList([1.0]).search_key(), TypedList([-0.0]), [1, 1], {0: 0}, 2, 1
    )
    assert not values and limit == 2

    s = search("inc", "int_to_float")
    with pytest.raises(ValueError, match="incompatible"):
        s.solve(
            TypedList([2]),
            TypedList([3.0]),
            s.rules(float, [1, 1]),
            10,
            costs=[1, 1],
            inverses={1: 0},
        )


@pytest.mark.parametrize("interior", [False, True])
def test_join_rechecks_order_sensitive_dict_items_at_the_actual_meeting_point(interior):
    from wandering_light.function_def import FunctionDef

    def make_dict(name, kind):
        return FunctionDef(
            name=name,
            input_type=f"builtins.{kind}",
            output_type="builtins.dict",
            code="return dict(x)",
        )

    items = next(fn for fn in basic_fns.functions if fn.name == "dict_items")
    s = TypedSearch(
        [items, make_dict("from_pairs", "list"), make_dict("build", "tuple")]
    )
    costs = [1, 1, 1]
    rules = s.rules(list, costs)
    pairs = [("a", 1), ("b", 2)]
    goal = TypedList([pairs])
    cap = 3 + int(interior)

    def solve(entries):
        start = TypedList([tuple(entries) if interior else dict(entries)])
        return s.solve(
            start, goal, rules, cap, inverses={0: 1}, costs=costs, reverse_cap=2
        )

    # Identical dictionary keys and values can have different observable orders.
    assert solve(pairs[::-1]) == (None, cap)
    path = ("build", "dict_items") if interior else ("dict_items",)
    assert solve(pairs) == (path, cap)


def test_prune_only_the_branch_that_lost_a_required_distinction():
    # Once mod2 has merged the inputs, every continuation will keep them equal.
    solver = search("mod2", "inc")
    x, y = TypedList([1, 3]), TypedList([3, 5])
    rules = solver.rules(int, [1, 1])
    assert solver.solve(x, y, rules, 4) == (None, 4)
    assert solver.solve(x, y, rules, 3, prune_conflicts=True) == (None, 3)
    assert solver.solve(x, y, rules, 4, prune_conflicts=True) == (("inc", "inc"), 4)
    # A shared answer permits the same merge, even as an intermediate.
    assert solver.solve(x, TypedList([2, 2]), rules, 4, prune_conflicts=True) == (
        ("mod2", "inc"),
        4,
    )


def test_required_differences_use_grading_equality_and_protect_signed_zero():
    solver = search("f_reciprocal", "float_to_str")
    rules = solver.rules(str, [1, 1])
    x = TypedList([float("inf"), float("-inf")])
    goal = TypedList(["0.0", "-0.0"])
    program, _ = solver.solve(x, goal, rules, 10, prune_conflicts=True)
    assert program == ("f_reciprocal", "float_to_str")
    solver = search("mod2", "int_to_float")
    assert solver.solve(
        TypedList([2, 4]),
        TypedList([0.0, -0.0]),
        solver.rules(float, [1, 1]),
        10,
        prune_conflicts=True,
    )[0] == ("mod2", "int_to_float")


def test_pruning_preserves_shortest_answers_on_a_small_finite_machine():
    from itertools import product

    solver = search("neg", "abs", "mod2")
    rules = solver.rules(int, [1, 1, 1])
    inputs = TypedList([-2, -1, 0])
    for values in product(range(-2, 3), repeat=3):
        goal = TypedList(list(values))
        ordinary, used = solver.solve(inputs, goal, rules, 1000)
        pruned, after = solver.solve(inputs, goal, rules, 1000, prune_conflicts=True)
        assert ordinary == pruned
        assert after <= used < 1000


def test_learn_from_a_failed_search_and_defer_a_known_mismatch():
    solver = search("dec", "inc")
    rules = solver.rules(int, [1, 1])
    # A failed search still teaches us dec(4) == 3.
    history = ItemHistory()
    assert solver.solve(TypedList([4]), TypedList([9]), rules, 1, collect=history) == (
        None,
        1,
    )
    merged = ItemHistory()
    merged.merge(history)
    table = merged.compile()
    x, y = TypedList([2, 4]), TypedList([3, 5])
    assert solver.solve(x, y, rules, 1) == (None, 1)
    assert solver.solve(x, y, rules, 1, delays=table) == (("inc",), 1)
    # Keep dec when its response agrees or when nothing is known.
    for value in [4, 5]:
        assert solver.solve(
            TypedList([value]), TypedList([value - 1]), rules, 1, delays=table
        ) == (("dec",), 1)
    # A mismatch is still legal as an intermediate.
    assert solver.solve(x, TypedList([0, 2]), rules, 4, delays=table) == (None, 4)
    assert solver.solve(x, TypedList([0, 2]), rules, 5, delays=table) == (
        ("dec", "dec"),
        5,
    )


def test_delays_keep_type_bound_order_on_unseen_items_and_collect_cycles():
    solver = search("inc", "dec", "double")
    prices = [1, 1, 2]
    rules = solver.rules(int, prices)
    history = ItemHistory()
    solver.solve(TypedList([100]), TypedList([101]), rules, 1, collect=history)
    for n in range(15):
        args = (TypedList([1, 2]), TypedList([9, 11]), rules, n)
        a, b = Cycles(), Cycles()
        assert solver.solve(*args, observe=a) == solver.solve(
            *args, observe=b, delays=history.compile()
        )
        assert a == b


def test_delayed_arrival_reopens_a_state_and_discards_stale_work():
    # Both actions reach 2 from 1. The remembered mismatch moves inc to
    # priority 4 so double reaches 2 first at cost 3. inc can still reopen
    # 2 with cost 2, and the answer uses the cheaper route from then on.
    solver = search("inc", "double")
    rules = solver.rules(int, [2, 3])
    x = TypedList([1])
    history = ItemHistory()
    solver.solve(x, TypedList([2]), rules, 1, collect=history)
    table = history.compile()
    assert solver.solve(x, TypedList([3]), rules, 3, delays=table) == (
        ("inc", "inc"),
        3,
    )
    # With a stale expansion, inc from 2 runs twice before inc from 3.
    assert solver.solve(x, TypedList([5]), rules, 7, delays=table) == (
        ("inc", "double", "inc"),
        7,
    )


def test_item_memory_does_not_treat_signed_zeros_as_one_value():
    solver = search("float_to_str")
    history = ItemHistory()
    solver.solve(
        TypedList([-0.0]),
        TypedList(["-0.0"]),
        solver.rules(str, [1]),
        1,
        collect=history,
    )
    assert not history.compile()
