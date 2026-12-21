import pytest

from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


@pytest.fixture(scope="module")
def solver():
    return Solver()


def test_clock_can_trigger_joins_before_forward_attempts_run_out(solver):
    inputs, outputs = ("11 17", "7 -5"), ("28", "2")
    result = solver.solve(
        inputs, outputs, attempts=50000, joins=0.1, forward_fraction=0
    )
    assert_replays(result, inputs, outputs)
    assert result["attempts"] == result["join_attempts"] <= 5000
    with pytest.raises(ValueError, match="forward_fraction"):
        solver.solve(inputs, outputs, attempts=50000, joins=0.1, forward_fraction=-1)


@pytest.mark.parametrize("policy_ns", [50_000, 650_000])
def test_join_and_native_deadline_share_the_clock_after_encoding(
    solver, monkeypatch, policy_ns
):
    from types import SimpleNamespace

    from experiments.traced_fragments import search

    calls = []

    def capture(*args):
        forward, blocked, work = args[-3:]
        assert blocked is None and work is None
        calls.append((args[10], forward))
        return -3

    ticks = iter([0, 120_000])
    monkeypatch.setattr(
        search, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks))
    )
    monkeypatch.setattr(solver, "search", capture)
    budget_ns = 20_000_000 - policy_ns
    solver.solve(
        ("3",),
        ("8",),
        attempts=50000,
        seconds=budget_ns / 1e9,
        joins=0.1,
        forward_fraction=0.9,
    )
    ((total, forward),) = calls
    assert total == pytest.approx(budget_ns - 120_000, abs=1)
    assert total - forward == pytest.approx(total / 10, abs=1)


def test_encoding_can_spend_the_remaining_clock(solver, monkeypatch):
    from types import SimpleNamespace

    from experiments.traced_fragments import search

    ticks = iter([0, 100_001])
    monkeypatch.setattr(
        search, "time", SimpleNamespace(monotonic_ns=lambda: next(ticks))
    )
    monkeypatch.setattr(solver, "search", lambda *args: pytest.fail("out of time"))
    result = solver.solve(("1",), ("1",), attempts=50000, seconds=0.0001)
    assert result["termination"] == "timeout"
    assert result["attempts"] == 0


def assert_replays(result, inputs, outputs):
    assert result["termination"] == "found"
    assert result["joined"]
    for given, wanted in zip(inputs, outputs, strict=True):
        actual, _ = run_program(result["program"], parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)


@pytest.mark.parametrize(
    ("word", "inputs", "outputs"),
    [
        ("add", ("11 17", "7 -5"), ("28", "2")),
        ("sub", ("11 17", "7 -5"), ("-6", "12")),
        ("mul", ("11 17", "7 -5"), ("187", "-35")),
        ("pack2", ("11 17", "7 -5"), ("(11 17)", "(7 -5)")),
        ("cat", ("(1 2) (3 4)", "(5) (6 7 8)"), ("(1 2 3 4)", "(5 6 7 8)")),
    ],
)
def test_terminal_joins_replay_within_one_shared_cap(solver, word, inputs, outputs):
    plain = solver.solve(inputs, outputs, attempts=8)
    assert plain["termination"] == "budget"
    assert plain["join_attempts"] == 0
    result = solver.solve(inputs, outputs, attempts=8, joins=1.0)
    assert_replays(result, inputs, outputs)
    assert result["actions"][-1] == word
    assert 2 <= result["join_attempts"] == result["attempts"] <= 8
    assert result["executions"] == len(inputs)


def test_terminal_join_uses_a_fragment_retained_by_forward_search():
    words = [w for w in vocabulary() if w.name in {"add", "inc"}]
    solver = Solver(words)
    costs = [30 if w.name == "add" else 1 for w in words]
    inputs, outputs = ("7 11", "22 43"), ("19", "66")
    result = solver.solve(inputs, outputs, costs=costs, attempts=14, joins=0.5)
    assert_replays(result, inputs, outputs)
    assert "inc" in result["actions"] and result["actions"][-1] == "add"
    assert result["cost"] == 3 + 3 + 1 + 30
    assert result["attempts"] - result["join_attempts"] == 7
    assert result["attempts"] <= 14


def test_terminal_join_chooses_the_cheapest_learned_word(solver):
    inputs, outputs = ("2 2 5", "2 2 8"), ("4", "4")
    for winner in ("add", "mul"):
        prices = [1 if w.name == winner else 14 for w in solver.words]
        result = solver.solve(inputs, outputs, costs=prices, attempts=8, joins=1.0)
        assert_replays(result, inputs, outputs)
        assert result["actions"][-1] == winner
        assert result["cost"] == 7


def test_terminal_join_prefers_lower_total_cost_over_first_match():
    words = [w for w in vocabulary() if w.name in {"add", "sub", "inc"}]
    solver = Solver(words)
    prices = {"add": 3, "sub": 4, "inc": 2}
    inputs, outputs = ("7 11 26", "22 43 88"), ("19", "66")
    result = solver.solve(
        inputs, outputs, costs=[prices[w.name] for w in words], attempts=15, joins=0.8
    )
    assert_replays(result, inputs, outputs)
    assert result["actions"][-1] == "sub"
    assert result["cost"] == 3 + 3 + 4


def test_terminal_join_honors_forward_hits_and_small_budgets(solver):
    inputs, outputs = ("11 17", "7 -5"), ("28", "2")
    found = solver.solve(inputs, outputs, attempts=1000, joins=0.5)
    assert found["termination"] == "found"
    assert found["join_attempts"] == 0
    assert not found["joined"]
    assert solver.solve(inputs, outputs, attempts=1, joins=1.0) == solver.solve(
        inputs, outputs, attempts=1
    )
    result = solver.solve(inputs, ("12345", "54321"), attempts=2, joins=1.0)
    assert result["termination"] == "budget"
    assert result["attempts"] == result["join_attempts"] == 1
    assert not result["joined"]


def test_terminal_product_checks_exact_division_and_overflow():
    solver = Solver([w for w in vocabulary() if w.name == "mul"])
    result = solver.solve(
        ("-1 3", "-2 5"), ("-9223372036854775808", "21"), attempts=5, joins=1.0
    )
    assert result["termination"] == "budget"
    assert result["attempts"] == result["join_attempts"] == 2
    assert not result["joined"]


def test_fragment_memo_keeps_value_identity_across_scratch_stack_resets():
    solver = Solver([w for w in vocabulary() if w.name == "sum"])
    inputs = ("(1 2)", "(5 -1)", "()", "(1 2)")
    outputs = ("3", "4", "0", "3")
    result = solver.solve(inputs, outputs, attempts=1)
    assert result["termination"] == "found"
    assert (
        result["executions"] == 3
    )  # The repeated argument still shares its memo entry.
    for given, wanted in zip(inputs, outputs, strict=True):
        actual, _ = run_program(result["program"], parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)
