import sys
from types import SimpleNamespace

import pytest

from experiments.traced_fragments import indexed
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


def test_indexed_reports_inverse_ids_by_subproblem():
    solver = solver_with("add")
    solver = Solver(solver.words, inverses={7: (0, 1, "ii", ("sub",), 1)})
    result = solve_indexed(
        solver, None, ("2 3", "3 8"), ("(3 4)", "(8 9 10)"), attempts=60, joins=1
    )
    assert result["termination"] == "found"
    assert result["indexed_inverse_rules"] == {"indexed-item": 7}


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


def test_nested_clock_is_split_after_pricing_and_charges_all_subcalls(monkeypatch):
    solver = solver_with("add")
    times = []
    now = [1.0]
    monkeypatch.setattr(indexed, "time", SimpleNamespace(monotonic=lambda: now[0]))

    def price(xs, ys):
        now[0] += 0.012
        return [w.cost for w in solver.words]

    def solve(xs, ys, **kwargs):
        times.append((kwargs["seconds"], kwargs["forward_fraction"]))
        now[0] += 0.05
        return solver.solve(xs, ys, **kwargs)

    result = solve_indexed(
        SimpleNamespace(solve=solve),
        price,
        ("2", "3"),
        ("(0 1)", "(0 1 2)"),
        attempts=150,
        joins=0.1,
        deadline=1.3,
        timed_joins=True,
    )
    assert result["termination"] == "found"
    assert times[0] == pytest.approx((0.288 / 3, 0.9))
    assert times[1] == pytest.approx((0.226, 0.9))
    assert len(times) == 2


def test_indexed_safety_alarm_is_distinct_from_a_spent_clock(monkeypatch):
    def fail(xs, ys):
        raise TimeoutError

    def forbidden(xs, ys):
        pytest.fail("no time left for prediction")

    monkeypatch.setattr(indexed, "time", SimpleNamespace(monotonic=lambda: 1.0))
    for price, limit, expected in [
        (fail, 1.3, "indexed_safety_timeout"),
        (forbidden, 0.9, "timeout"),
    ]:
        row = solve_indexed(
            None, price, ("2",), ("(0 1)",), attempts=120, joins=0.1, deadline=limit
        )
        assert row["termination"] == expected
        assert row["attempts"] == 0


@pytest.mark.parametrize(
    ("remaining", "expected"), [(10.0, "timeout"), (0.1, "indexed_safety_timeout")]
)
def test_replay_shortens_only_a_later_safety_alarm(monkeypatch, remaining, expected):
    solver = solver_with("add")
    alarms = []
    clock = [10.0]

    def slow(program, xs):
        clock[0] += 0.1
        raise TimeoutError

    monkeypatch.setattr(indexed, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(indexed, "run_program", slow)
    monkeypatch.setattr(
        indexed,
        "signal",
        SimpleNamespace(
            ITIMER_REAL=0,
            getitimer=lambda _: (remaining, 0),
            setitimer=lambda _, seconds: alarms.append(seconds),
        ),
    )
    row = solve_indexed(
        solver,
        None,
        ("2", "3"),
        ("(0 1)", "(0 1 2)"),
        attempts=150,
        joins=0.0,
        deadline=10.5,
    )
    assert row["program"] is None
    assert row["termination"] == expected
    assert alarms == pytest.approx([0.5, 9.9] if remaining > 1 else [])


@pytest.mark.parametrize("timed", [False, True])
@pytest.mark.parametrize(
    ("reserve", "first"), [(None, 50), (10, 90), (50, 50), (99, 1)]
)
def test_runner_charges_the_direct_and_nested_search(
    monkeypatch, timed, reserve, first
):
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
        solve_ms=100 if timed else None,
        timed_joins=timed,
        indexed=True,
    )

    if reserve is not None:
        config.indexed_reserve = reserve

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
        assert attempts == first
        if timed:
            assert kwargs["seconds"] == pytest.approx(0.045)
            assert kwargs["forward_fraction"] == 0.9
            return miss(attempts) | {"termination": "timeout"}
        return miss(attempts)

    def fallback(solver, policy, xs, ys, *, attempts, joins, deadline, timed_joins):
        assert timed_joins == timed
        if timed:
            assert deadline == pytest.approx(10.1)
        else:
            assert deadline is None
        assert attempts == config.attempts - first
        return miss(attempts)

    if timed:
        ticks = iter([10, 10.01, 10.09])
        monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=direct))
    monkeypatch.setattr(run, "CONFIG", config)
    monkeypatch.setattr(run, "solve_indexed", fallback)
    row = run.solve_one(task)
    assert row["solved"] is False
    assert row["attempts"] == 101
    assert row["executions"] == 202
    assert row["join_attempts"] == 6
    assert row["retained"] == 8
    assert row["indexed_attempts"] == config.attempts - first


@pytest.mark.parametrize(
    "flags",
    [
        ["--indexed-reserve", "10"],
        ["--indexed", "--indexed-reserve", "0"],
        ["--indexed", "--indexed-reserve", "100"],
    ],
)
def test_reserve_needs_indexed_and_a_valid_percent(monkeypatch, capsys, flags):
    from experiments.traced_fragments import run

    args = ["run", "data", "out", "--slice", "tune", "--attempts", "100", *flags]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(SystemExit):
        run.main()
    assert "--indexed-reserve requires" in capsys.readouterr().err
