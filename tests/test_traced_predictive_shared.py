from itertools import product

import pytest

from experiments.traced_fragments.predictive import Machine
from experiments.traced_fragments.predictive_shared import share


def square(scale):
    # State is (scale * sum**2, sum, 1); x adds one, y subtracts one.
    return Machine(
        {
            letter: (
                (scale, k, 1),
                (((1, 2 * k * scale, scale), (0, 1, k), (0, 0, 1)), 1),
            )
            for letter, k in (("x", 1), ("y", -1))
        }
    )


def test_answers_precede_hidden_coordinates_and_teach_with_a_hidden_prediction():
    one = Machine(dict.fromkeys("xy", ((1,), (((1,),), 1))))
    donors = square(1), square(3), one
    joint = share(donors, "xy")
    assert joint.coordinates == ((0, 0), (2, 0), (0, 1))
    assert joint.histories == (("x",), ("y",), ("x", "x"))
    assert joint.rules["x"] == ((1, 1, 1), (((1, 1, 2), (0, 1, 0), (0, 1, 1)), 1))
    assert joint.readout == (((1, 0, 0), (3, 0, 0), (0, 1, 0)), 1)
    assert joint.run(()) == ()
    assert joint.run("xz") is None
    learner = joint.teach([1, -1, 2])
    assert learner.rules is joint.rules
    assert learner.run("xyxyy") == (1, 0, 1, 0, -1)
    for seq in product("xy", repeat=5):
        answers = zip(*(m.run(seq) for m in donors), strict=True)
        assert joint.run(seq) == tuple(answers)


def test_another_answer_can_replace_a_hidden_coordinate_in_the_update():
    # The first machine remembers a + b to return it on the next step.
    # The second answers b, making the first machine's extra value redundant.
    first = Machine({"x": ((2, 5), (((0, 1), (0, 1)), 1))})
    second = Machine({"x": ((3,), (((0,),), 1))})
    joint = share((first, second), "x")
    assert joint.coordinates == ((0, 0), (1, 0))
    assert joint.histories == (("x",), ("x", "x"))
    assert joint.rules["x"] == ((2, 3), (((1, 1), (0, 0)), 1))
    assert joint.run("xxx") == ((2, 3), (5, 0), (5, 0))


def test_alphabet_restriction_and_affine_transfer():
    product_machine = Machine({x: ((x,), (((x,),), 1)) for x in (0, 2, 3)})
    joint = share([product_machine], [2, 0], constant=True)
    assert joint.coordinates == ((None, -1), (0, 0))
    assert joint.histories == ((2,), (0,))
    assert tuple(joint.rules) == (2, 0)
    assert joint.run([3]) is None
    line = joint.teach([9, 3])
    assert line.run([2, 2, 0]) == (9, 15, 3)
    no_offset = share([product_machine], [2, 3])
    assert no_offset.histories == ((2,),)
    half = no_offset.teach([1])
    assert half.run([2, 3]) == (1, 3)
    assert half.run([3]) is None


def test_scaled_witnesses_and_fractional_hidden_failure():
    # Halving a discarded prediction can fail earlier in the original model.
    m = Machine({"h": ((2, 1), (((1, 0), (0, 1)), 2))})
    joint = share([m], "h", constant=True)
    assert joint.histories == (("h",), ("h", "h"))
    assert m.run("hh") is None
    assert joint.run("hh") == ((2,), (1,))
    assert joint.teach([5, 3]).run("hh") == (5, 3)
    assert joint.run("hhh") is None


def test_unreachable_directions_and_incomplete_lessons():
    # All transitions are unreachable from zero, including the invertible ones.
    zero = Machine({"z": ((0,), (((2,),), 1))})
    shared = share([zero, zero], "z")
    assert shared.coordinates == shared.histories == ()
    assert shared.run("zzz") == ((0, 0),) * 3
    assert shared.teach([]).run("zz") == (0, 0)
    scalar = share([zero], "z", constant=True)
    assert scalar.teach([None]) is None
    with pytest.raises(ValueError, match="witness"):
        scalar.teach([])
    with pytest.raises(ValueError, match="integer"):
        scalar.teach([1.5])
    with pytest.raises(ValueError, match="alphabet"):
        share([zero], "zz")
    with pytest.raises(ValueError, match="alphabet"):
        share([zero], "xy")
