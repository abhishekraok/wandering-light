import math

import pytest

from experiments.traced_fragments.search import N_EFFECTS, Solver
from experiments.traced_fragments.words import vocabulary


def solver_with(*names):
    return Solver([word for word in vocabulary() if word.name in names])


@pytest.mark.parametrize(
    ("words", "inputs", "outputs"),
    [
        (
            ("inc", "dec", "neg", "sq"),
            ("9223372036854775805", "-9223372036854775807"),
            ("9223372036854775807", "-9223372036854775805"),
        ),
        (
            ("reverse", "tail", "sort"),
            ("(4 2 6 1)", "(7 3 9 2)"),
            ("(1 6 2)", "(2 9 3)"),
        ),
    ],
)
def test_trace_is_deterministic_and_preserves_the_selected_result(
    words, inputs, outputs
):
    solver = solver_with(*words)
    baseline = solver.solve(inputs, outputs, attempts=100)
    result = solver.solve(inputs, outputs, attempts=100, trace=True)
    assert result == solver.solve(inputs, outputs, attempts=100, trace=True)
    contrasts = result.pop("contrasts")
    assert result == baseline
    assert result["termination"] == "found"
    assert 0 < len(contrasts) <= 128
    assert any(positive != negative for positive, negative in contrasts)
    for pair in contrasts:
        assert len(pair) == 2
        for vector in pair:
            assert len(vector) == N_EFFECTS
            assert all(math.isfinite(value) and -1 <= value <= 1 for value in vector)


def test_effect_penalties_charge_computed_intermediates_only():
    solver = solver_with("inc")
    inputs, outputs = ("7", "22"), ("9", "24")
    baseline = solver.solve(inputs, outputs, attempts=100)
    assert baseline == solver.solve(
        inputs, outputs, attempts=100, effect=[0] * (N_EFFECTS + 1)
    )
    penalty = [0] * N_EFFECTS + [100]
    result = solver.solve(inputs, outputs, attempts=100, effect=penalty)
    assert result["program"] == baseline["program"]
    assert result["cost"] == baseline["cost"] + 12


def test_trace_works_for_a_terminal_join():
    solver = solver_with("inc", "dec", "add")
    costs = [30 if word.name == "add" else 1 for word in solver.words]
    inputs, outputs = ("7 11", "22 43"), ("19", "66")
    options = {"costs": costs, "attempts": 16, "joins": 0.5}
    baseline = solver.solve(inputs, outputs, **options)
    result = solver.solve(inputs, outputs, trace=True, **options)
    assert result.pop("contrasts")
    assert result == baseline
    assert result["joined"]


def test_trace_without_a_proper_computed_subfragment_is_empty():
    solver = solver_with("inc")
    assert solver.solve(("7",), ("7",), attempts=1, trace=True)["contrasts"] == []
    assert solver.solve(("7",), ("19",), attempts=1, trace=True)["contrasts"] == []


def test_effect_arguments_are_validated():
    solver = solver_with("inc")
    with pytest.raises(ValueError, match="fits=1"):
        solver.solve(("7",), ("8",), attempts=1, trace=True, fits=2)
    with pytest.raises(ValueError, match="finite"):
        solver.solve(("7",), ("8",), attempts=1, effect=[0] * N_EFFECTS + [math.inf])
