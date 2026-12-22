import pytest

from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import Word
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program

ADD = Word("add", "ii", 30, ("add",), True)
INC = Word("inc", "i", 1, ("1", "add"), False)


def assert_replays(result, inputs, outputs):
    assert result["termination"] == "found"
    assert result["joined"]
    for given, wanted in zip(inputs, outputs, strict=True):
        actual, _ = run_program(result["program"], parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)


@pytest.mark.parametrize("cache_calls", [False, True])
def test_diagonal_join_charges_probe_and_verification(cache_calls):
    inputs, outputs = ("2", "3"), ("4", "6")
    body = ("1", "1", "add", "div")
    rules = [(0, 0, "i", body, 10), (0, 0, "i", body, 1)]
    result = Solver([ADD], inverses=rules, cache_calls=cache_calls).solve(
        inputs, outputs, attempts=2, joins=1
    )
    assert_replays(result, inputs, outputs)
    assert result["inverse_rule"] == 1
    assert result["actions"] == ("copy-0", "copy-0", "add")
    assert result["attempts"] == result["join_attempts"] == 2
    assert result["executions"] == 4


def test_false_inverse_is_checked_on_later_examples():
    # The inverse predicts (0, 3), but inc(3) disagrees on the second example.
    rules = [(0, 0, "i", ("dup", "mul", "1", "sub"), 1)]
    result = Solver([INC], inverses=rules).solve(
        ("0", "3"), ("1", "2"), attempts=2, joins=1
    )
    assert not result["joined"]
    assert result["program"] is None and result["inverse_rule"] is None
    assert result["attempts"] == result["join_attempts"] == 2
    assert result["executions"] == 4


@pytest.mark.parametrize(
    ("argument", "body", "charges"), [(0, ("add",), 2), (1, ("swap", "sub"), 3)]
)
def test_inverse_uses_correct_argument_order(argument, body, charges):
    sub = Word("sub", "ii", 30, ("sub",), False)
    inputs, outputs = ("7 2", "13 5"), ("5", "8")
    result = Solver([sub], inverses=[(0, argument, "ii", body, 1)]).solve(
        inputs, outputs, attempts=4, joins=1
    )
    assert_replays(result, inputs, outputs)
    assert result["join_attempts"] == charges


def test_only_attempt_limited_joins_can_complete_a_pending_complement():
    inputs, outputs = ("7 11", "22 43"), ("19", "66")
    solver = Solver([ADD, INC], lazy=True, inverses=[(0, 1, "ii", ("sub",), 1)])
    for engine in (solver, Solver([ADD, INC], lazy=True)):
        timed = engine.solve(
            inputs, outputs, attempts=4, joins=0.5, forward_fraction=0.9
        )
        assert not timed["joined"] and timed["program"] is None
    result = solver.solve(inputs, outputs, attempts=4, joins=0.5)
    assert_replays(result, inputs, outputs)
    assert result["actions"] == ("copy-0", "copy-1", "inc", "add")
    assert result["attempts"] == 4 and result["join_attempts"] == 2
    assert result["executions"] == 7


def test_join_completes_delayed_known_operand_and_screens_wrong_first_values():
    inputs, outputs = ("7 11", "22 43"), ("20", "67")
    solver = Solver([ADD, INC], lazy=True, inverses=[(0, 1, "ii", ("sub",), 1)])
    result = solver.solve(inputs, outputs, attempts=6, joins=2 / 3)
    assert_replays(result, inputs, outputs)
    assert result["actions"].count("inc") == 2
    assert result["attempts"] == 6 and result["join_attempts"] == 4
    assert result["executions"] == 10


@pytest.mark.parametrize("cache_calls", [False, True])
def test_inverse_fuel_commits_only_the_probe(cache_calls):
    inputs, outputs = (
        ("(" + " ".join(["0"] * 150) + ")",),
        ("(" + " ".join(["1"] * 150) + ")",),
    )
    map_inc = Word("map-inc", "l", 30, ("[", "1", "add", "]", "map"), False)
    inverse = ("[", "1", "sub", "]", "map")
    padded = ("[", "dup", "drop", "]", "map") * 8 + inverse
    for body in (inverse, padded):
        result = Solver(
            [map_inc], inverses=[(0, 0, "l", body, 1)], cache_calls=cache_calls
        ).solve(inputs, outputs, attempts=2, joins=1)
        if body == inverse:
            assert_replays(result, inputs, outputs)
            assert result["attempts"] == result["join_attempts"] == 2
        else:
            assert result["program"] is None and result["inverse_rule"] is None
            assert (
                result["attempts"]
                == result["join_attempts"]
                == result["executions"]
                == 1
            )


def test_no_reserve_parity_and_empty_menu_does_not_use_handwritten_joins():
    inputs, outputs = ("2 3", "4 5"), ("5", "9")
    plain = Solver([ADD])
    configured = Solver([ADD], inverses=[(0, 1, "ii", ("sub",), 1)])
    empty = Solver([ADD], inverses=[])
    assert plain.solve(inputs, outputs, attempts=6) == configured.solve(
        inputs, outputs, attempts=6
    )
    assert plain.solve(inputs, outputs, attempts=1) == configured.solve(
        inputs, outputs, attempts=1, joins=1
    )
    assert_replays(plain.solve(inputs, outputs, attempts=2, joins=1), inputs, outputs)
    skipped = empty.solve(inputs, outputs, attempts=2, joins=1)
    assert skipped["program"] is None and skipped["join_attempts"] == 0


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ((-1, 0, "i", ("1",), 1), "original word"),
        ((0, 0, "i", ("1",), 0), "inverse price"),
        ((0, 2, "ii", ("sub",), 1), "argument signature"),
        ((0, 0, "il", ("sub",), 1), "operand type"),
        ((0, 0, "i", (), 1), "1-1024"),
        ((0, 0, "i", ("missing",), 1), "unknown inverse opcode"),
    ],
)
def test_rejects_invalid_inverse_configuration(rule, message):
    with pytest.raises(ValueError, match=message):
        Solver([ADD], inverses=[rule])
