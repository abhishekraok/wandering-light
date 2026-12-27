from fractions import Fraction

from experiments.traced_fragments.predictive import Machine
from experiments.traced_fragments.predictive_edits import reversible


def test_replace_uses_hidden_state_and_matches_a_fresh_run():
    # The state is (sum squared, sum, 1). The first entry alone loses the sign.
    alphabet = (0, 1, -2, 2, 2**80 + 1)
    machine = Machine(
        {
            x: ((x * x, x, 1), (((1, 2 * x, x * x), (0, 1, x), (0, 0, 1)), 1))
            for x in alphabet
        }
    )
    editor = reversible(machine)
    assert editor.operators == 3
    assert editor.inverse[1] == (((1, -2, 1), (0, 1, -1), (0, 0, 1)), 1)
    assert editor.replace(editor.start((2, 0)), 0, 1) == (9, 3, 1)
    assert editor.replace(editor.start((-2, 0)), 0, 1) == (1, -1, 1)
    data = [-2, 1, 1, 2]
    state = editor.start(iter(data))
    for i, new in [(1, alphabet[-1]), (0, 2), (3, 2), (1, -2)]:
        state = editor.replace(state, data[i], new)
        data[i] = new
        assert state == editor.start(data)
        assert state[0] == machine.run(data)[-1] == sum(data) ** 2


def test_do_not_round_or_reject_a_fractional_intermediate():
    machine = Machine({"a": ((1,), (((2,),), 1)), "b": ((3,), (((6,),), 1))})
    editor = reversible(machine)
    assert editor.empty == (Fraction(1, 2),)
    assert editor.inverse["a"] == (((1,),), 2)
    assert editor.replace(editor.start("a"), "a", "b") == editor.start("b") == (3,)
    assert editor.replace(editor.start("ba"), "b", "a") == (2,)


def test_integer_execution_and_missing_symbols():
    # A rational identity permits the edit even if the edited input has
    # a fractional intermediate prefix when run from scratch.
    machine = Machine({"h": ((1,), (((1,),), 2)), "d": ((4,), (((2,),), 1))})
    editor = reversible(machine)
    assert editor.start("") is None
    assert editor.start("dz") is None
    assert editor.replace((4,), "z", "d") is None
    assert editor.replace((4,), "d", "z") is None
    assert editor.start("hh") is None
    assert editor.replace(editor.start("hd"), "d", "h") is None
    assert editor.start("hhd") is None
    assert editor.replace(editor.start("dhd"), "d", "h") == (1,)


def test_reject_singular_or_incompatible_starts():
    singular = Machine({"x": ((1, 1), (((1, 2), (2, 4)), 1))})
    assert reversible(singular) is None
    incompatible = Machine({"x": ((1,), (((1,),), 1)), "y": ((3,), (((2,),), 1))})
    assert reversible(incompatible) is None


def test_two_invertible_shears_share_the_same_start_but_order_matters():
    # Both start at (1, 1). The order of the shears changes the result.
    m = Machine(
        {"x": ((1, 2), (((1, 0), (1, 1)), 1)), "y": ((2, 1), (((1, 1), (0, 1)), 1))}
    )
    assert m.run("xy")[-1] != m.run("yx")[-1]
    assert reversible(m) is None
