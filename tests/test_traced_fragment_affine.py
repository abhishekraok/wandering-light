import sys

import pytest

from experiments.traced_fragments import affine, run
from experiments.traced_fragments.search import OutputFit, Solver
from experiments.traced_fragments.words import Word
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


def propose(inputs, outputs, price=64):
    # One constant sets the maximum retained price. Only the inputs can vary.
    solver = Solver([Word("zero", "", price, ("0",), False)])
    proposal = OutputFit()
    direct = solver.solve(inputs, outputs, attempts=100)
    row = solver.solve(inputs, outputs, attempts=100, output_fit=proposal)
    assert row == direct
    affine.complete(row, proposal, solver.words, inputs, outputs)
    return row


@pytest.mark.parametrize(
    ("inputs", "outputs", "kind", "probe", "want"),
    [
        (("-3", "-1", "1", "3"), ("-4", "-1", "2", "5"), "single", "5", "8"),
        (
            ("nil", "(0)", "(2)", "(-4 3)"),
            ("(9 -2)", "(9 0 -2)", "(9 4 -2)", "(9 -8 6 -2)"),
            "single",
            "(7 11)",
            "(9 14 22 -2)",
        ),
        (("3", "5", "8"), ("(1 3)", "(1 5)", "(1 8)"), "single", "9", "(1 9)"),
        (("3", "5", "8"), ("(-7 0)",) * 3, "constant", "9", "(-7 0)"),
        (("0 2", "2 4", "4 2", "6 0"), ("2", "3", "0", "-3"), "pair", "8 10", "6"),
        (
            ("(1 2) 3", "(3 4) 5", "(6) 2"),
            ("(4 5)", "(8 9)", "(8)"),
            "pair",
            "(-5 7) 1",
            "(-4 8)",
        ),
        (
            ("3 (1 2)", "5 (3 4)", "2 (6)"),
            ("(2 1)", "(2 1)", "(-4)"),
            "pair",
            "1 (-5 7)",
            "(6 -6)",
        ),
        (
            ("(1 3) (2 4)", "(5 7) (1 8)"),
            ("(-3 -7)", "(-6 -15)"),
            "pair",
            "(1 -2 3) (2 3 4)",
            "(-3 -1 -7)",
        ),
    ],
)
def test_formula_generalizes_to_a_fresh_input(inputs, outputs, kind, probe, want):
    row = propose(inputs, outputs)
    assert row["affine"] == kind
    result, _ = run_program(row["program"], parse_stack(probe, basis=BASIS))
    assert result == parse_stack(want, basis=BASIS)


def test_minimum_support_and_price_limit():
    assert propose(("2", "3"), ("5", "7"))["program"] is None
    assert (
        propose(("1 1", "0 3", "2 7", "2 7"), ("2", "3", "9", "9"))["program"] is None
    )
    assert (
        propose(("0 2", "2 4", "4 2", "6 0"), ("2", "3", "0", "-3"), price=4)["program"]
        is None
    )
    assert (
        propose(("1", "2", str(2**30)), ("2", "3", str(2**30 + 1)))["program"] is None
    )


def test_direct_and_indexed_answers_take_priority_and_failed_replay_is_ignored():
    solver = Solver([Word("zero", "", 9, ("0",), False)])
    fit = OutputFit()
    inputs = ("1", "2", "3")
    row = solver.solve(inputs, ("5", "7", "9"), attempts=50, output_fit=fit)
    assert fit.kind == OutputFit.SINGLE
    affine.complete(row, fit, solver.words, inputs, ("5", "7", "10"))
    assert row["program"] is None
    interrupted = dict(row, termination="indexed_safety_timeout")
    affine.complete(interrupted, fit, solver.words, inputs, ("5", "7", "9"))
    assert interrupted["program"] is None
    row["program"] = ("indexed answer",)
    affine.complete(row, fit, solver.words, inputs, ("5", "7", "9"))
    assert row["program"] == ("indexed answer",)
    hit = solver.solve(inputs, inputs, attempts=50, output_fit=fit)
    assert hit["program"] is not None and fit.kind == 0


@pytest.mark.parametrize(
    "flags",
    [
        ["--slice", "mine"],
        ["--slice", "tune", "--solve-ms", "100"],
        ["--slice", "tune", "--fits", "2"],
    ],
)
def test_affine_is_for_fixed_attempt_evaluation(monkeypatch, capsys, flags):
    monkeypatch.setattr(
        sys, "argv", ["run", "data", "out", "--attempts", "100", "--affine", *flags]
    )
    with pytest.raises(SystemExit):
        run.main()
    assert "--affine needs" in capsys.readouterr().err
