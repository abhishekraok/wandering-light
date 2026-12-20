from experiments.traced_fragments.indexed import list_output, solve_indexed
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


def solver_with(*names):
    return Solver([word for word in vocabulary() if word.name in names])


def test_indexed_requires_all_targets_to_fit_the_list_contract():
    assert list_output(("(2)", "nil"))
    for outputs in (
        ("1", "(2)"),
        ("(2)", "1"),
        ("(2)", "1 2"),
        (),
        ("(2)", "(" + "0 " * 193 + ")"),
    ):
        assert not list_output(outputs)


def test_unread_aligned_items_do_not_restrict_the_returned_program():
    solver = solver_with("add")
    result = solve_indexed(
        solver,
        None,
        ("2 (8 9)", "3 (8 9 10)"),
        ("(0 2)", "(0 2 4)"),
        attempts=50,
        joins=0,
    )
    assert result["termination"] == "found"
    stack, _ = run_program(result["program"], parse_stack("4 (9)", basis=BASIS))
    assert stack == parse_stack("(0 2 4 6)", basis=BASIS)


def test_indexed_reuses_captured_offset_and_aligned_items():
    solver = solver_with("len", "add")
    inputs = ("(5 -1 4 8) 2", "(3 1 -7 9 16) -3", "(1 -5 6) 4")
    outputs = ("(7 1 6 10)", "(0 -2 -10 6 13)", "(5 -1 10)")
    calls = []

    def policy(xs, ys):
        calls.append((xs, ys))
        return [word.cost for word in solver.words]

    result = solve_indexed(solver, policy, inputs, outputs, attempts=150, joins=0)
    assert result["termination"] == "found"
    assert result["actions"] == ("indexed-length", "indexed-item")
    assert len(calls) == 2
    assert result["attempts"] <= 150
    stack, _ = run_program(
        result["program"], parse_stack("(17 9 2 8 -9 11) -4", basis=BASIS)
    )
    assert stack == parse_stack("(13 5 -2 4 -13 7)", basis=BASIS)


def test_indexed_replays_items_omitted_by_subsampling():
    solver = solver_with("add")
    out = list(range(13, 37))
    source = "24 13"
    clean = "(" + " ".join(map(str, out)) + ")"
    result = solve_indexed(solver, None, (source,), (clean,), attempts=150, joins=0)
    assert result["termination"] == "found"
    out[2] = 900
    changed = "(" + " ".join(map(str, out)) + ")"
    result = solve_indexed(solver, None, (source,), (changed,), attempts=150, joins=0)
    assert result["termination"] == "exhausted"
    assert result["program"] is None
    assert result["attempts"] > 0


def test_indexed_totals_respect_budget_and_unsupported_inputs():
    solver = solver_with("len", "add")
    result = solve_indexed(solver, None, ("(3 1) 8",), ("(11 9)",), attempts=1, joins=0)
    assert result["termination"] == "budget"
    assert result["attempts"] == 1
    unsupported = solve_indexed(solver, None, ("3",), ("5",), attempts=50, joins=0)
    assert unsupported["termination"] == "unsupported"
    assert unsupported["attempts"] == 0


def test_indexed_filter_captures_threshold_and_keeps_all_matching_duplicates():
    solver = solver_with("gt?")
    inputs = ("(-3 3 3 8 0) 2", "(2 -1 9 -2 9) 1")
    outputs = ("(3 3 8)", "(2 9 9)")
    result = solve_indexed(solver, None, inputs, outputs, attempts=100, joins=0)
    assert result["termination"] == "found"
    assert result["route"] == "indexed-filter"
    assert result["actions"] == ("indexed-filter",)
    assert result["attempts"] <= 50
    stack, _ = run_program(result["program"], parse_stack("(5 3 1 5) 3", basis=BASIS))
    assert stack == parse_stack("(5 5)", basis=BASIS)


def test_runner_charges_the_direct_and_nested_search(monkeypatch):
    from types import SimpleNamespace

    from experiments.traced_fragments import run

    task = SimpleNamespace(
        inputs=("[ (1 2) ]",),
        outputs=("[ (5 6) ]",),
        behaviour="mock",
        tags=("mbpp", "traced", "hand-written", "steps-2"),
    )
    config = SimpleNamespace(
        slice="tune",
        attempts=101,
        fits=1,
        joins=0.1,
        trace=False,
        solve_ms=None,
        timed_joins=False,
        indexed=True,
    )

    def miss(attempts):
        return {
            "program": None,
            "actions": None,
            "attempts": attempts,
            "termination": "budget",
            "executions": 2 * attempts,
            "join_attempts": 3,
            "retained": 4,
        }

    def direct(xs, ys, *, attempts, **kwargs):
        assert attempts == 50
        return miss(attempts)

    def fallback(solver, policy, xs, ys, *, attempts, joins):
        assert attempts == 51
        return miss(attempts)

    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=direct))
    monkeypatch.setattr(run, "CONFIG", config)
    monkeypatch.setattr(run, "solve_indexed", fallback)
    row = run.solve_one(task)
    assert row["solved"] is False
    assert row["attempts"] == 101
    assert row["executions"] == 202
    assert row["join_attempts"] == 6
    assert row["retained"] == 8
    assert row["indexed_attempts"] == 51
