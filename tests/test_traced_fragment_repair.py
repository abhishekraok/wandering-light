"""A matching internal value can protect an example during repair."""

import pytest

from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import Word
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program

NEG = Word("neg", "i", 3, ("0", "swap", "sub"), False)
INC = Word("inc", "i", 5, ("1", "add"), False)
SUB = Word("sub", "ii", 6, ("sub",), False)


@pytest.mark.parametrize(
    ("words", "inputs", "outputs", "cap", "actions"),
    [
        (
            [NEG, INC],
            ("-1 1", "-2 2", "-7 4"),
            ("2", "3", "8"),
            8,
            ("copy-1", "neg", "inc"),
        ),
        (
            [NEG, INC, SUB],
            ("3 -1 1", "7 -2 2", "11 -7 4"),
            ("-2", "-5", "-4"),
            42,
            ("copy-1", "neg", "copy-2", "sub"),
        ),
        (
            [NEG, INC, SUB],
            ("3 -1 1", "7 -2 2", "11 -7 4"),
            ("2", "5", "4"),
            42,
            ("copy-2", "copy-1", "neg", "sub"),
        ),
    ],
)
def test_replay_on_failure_replaces_one_argument(words, inputs, outputs, cap, actions):
    # The top input and the negation of the next agree except on the last pair.
    normal = cap - cap // 5
    original = Solver(words, lazy=True).solve(inputs, outputs, attempts=normal)
    assert original["program"] is None
    answer = Solver(words, lazy=True, repair=True).solve(inputs, outputs, attempts=cap)
    assert answer["repaired"] and answer["actions"] == actions
    assert answer["attempts"] == original["attempts"] + answer["repair_attempts"]
    assert 0 < answer["repair_attempts"] <= cap // 5
    assert 0 < answer["repair_scans"] <= normal * 32
    for given, wanted in zip(inputs, outputs, strict=True):
        result = run_program(answer["program"], parse_stack(given, basis=BASIS))
        assert not isinstance(result, str)
        assert result[0] == parse_stack(wanted, basis=BASIS)


def test_repair_budget_includes_joins_and_never_changes_an_ordinary_answer():
    words = [NEG, INC, SUB]
    inputs = ("3 -1 1", "7 -2 2", "11 -7 4")
    base = Solver(words, lazy=True, refine_joins=True, delay_by_type=True)
    solver = Solver(
        words, lazy=True, refine_joins=True, delay_by_type=True, repair=True
    )
    for cap in (3, 5, 42, 103, 2000):
        for target in (("1", "2", "4"), ("2", "5", "4"), ("2", "3", "80")):
            normal = cap - cap // 5
            a = base.solve(inputs, target, attempts=normal, joins=0.1)
            b = solver.solve(inputs, target, attempts=cap, joins=0.1)
            assert a["attempts"] + b["repair_attempts"] == b["attempts"] <= cap
            assert a["join_attempts"] == b["join_attempts"]
            assert b["repair_scans"] <= 32 * normal
            if a["program"] or cap < 5:
                assert not b["repair_attempts"] and not b["repair_scans"]
                assert a == {k: b[k] for k in a}
            if b["repaired"]:
                assert b["program"] and not a["program"]


def test_repair_needs_partial_success_and_a_separate_attempt_budget():
    solver = Solver([INC], lazy=True, repair=True)
    given, wanted = ("1", "2"), ("-1", "-2")
    result = solver.solve(given, wanted, attempts=100)
    assert result["program"] is None
    assert not result["repair_scans"] and not result["repair_attempts"]
    with pytest.raises(ValueError, match="repair"):
        Solver([INC], repair=True)
    with pytest.raises(ValueError, match="repair"):
        Solver([INC], repair=True, lazy=True, extension=(200, 100))
    with pytest.raises(ValueError, match="repair"):
        solver.solve(given, wanted, attempts=100, joins=0.1, forward_fraction=0.9)
