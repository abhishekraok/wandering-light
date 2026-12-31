import numpy as np
import pytest

from experiments.traced_fragments.indexed import solve_indexed
from experiments.traced_fragments.policy import Policy
from experiments.traced_fragments.search import OutputFit, Solver
from experiments.traced_fragments.words import Word, vocabulary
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
        forward, blocked, work, sites, count, repair, output_fit = args[-10:-3]
        predictions, accept, complete = args[-3:]
        assert predictions is None and not accept and not complete
        assert output_fit is None
        assert repair == 0
        assert sites is None and count == 0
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


INC = Word("inc", "i", 1, ("1", "add"), False)
ADD = Word("add", "ii", 140, ("add",), True)
LITERAL = Word("zero", "", 4, ("0",), False)


@pytest.mark.parametrize("inverses", [None, {7: (1, 1, "ii", ("sub",), 1)}])
def test_early_join_matches_independent_prefix(inverses):
    # Materialize an inc that has only been screened on the first stack.
    data = (("7 11", "22 43"), ("19", "66"))
    words = [INC, ADD] + [LITERAL] * 15
    args = {"lazy": True, "cache_calls": True, "inverses": inverses}
    control = Solver(words, **args).solve(*data, attempts=20, joins=0.5)
    result = Solver(words, early_joins=True, **args).solve(
        *data, attempts=103, joins=0.5
    )
    assert_replays(result, *data)
    assert result.pop("early_joined")
    assert result.pop("early_join_attempts") == control["join_attempts"]
    assert result == control


def test_missed_early_join_restores_promotable_columns_and_forward_order():
    # The join needs both inc columns completed, but misses by one. The
    # ordinary answer then needs one of those columns promoted for expansion.
    plus_two = Word("plus-two", "ii", 2, ("add", "1", "add", "1", "add"), False)
    words = [INC, ADD, plus_two] + [LITERAL] * 20
    args = (("7 11", "22 43"), ("21", "68"))
    direct = Solver(words, lazy=True).solve(*args, attempts=200, joins=0.5)
    result = Solver(words, lazy=True, early_joins=True).solve(
        *args, attempts=200, joins=0.5
    )
    assert result["program"] and not result["joined"]
    assert result["attempts"] - result["join_attempts"] == direct["attempts"]
    assert 0 < result["early_join_attempts"] == result["join_attempts"] <= 20
    for key in ("actions", "cost", "retained"):
        assert result[key] == direct[key]


def test_early_probes_and_final_joins_share_a_reserve():
    # Every unsuccessful inverse needs one probe, saving one for verification.
    solver = Solver(
        [INC, ADD._replace(cost=2)],
        lazy=True,
        early_joins=True,
        inverses=[(0, 0, "i", ("drop", "0"), 1)] * 120,
    )
    result = solver.solve(("10", "25"), ("1000", "997"), attempts=1000, joins=0.1)
    assert result["early_join_attempts"] == 19
    assert result["join_attempts"] == 99 and result["attempts"] == 999
    assert result["termination"] == "budget"


def test_early_joins_with_indexed_inputs():
    words = [INC, ADD] + [LITERAL] * 30
    model = {"prior": np.array([0, -9] + [0] * 30)}
    policy = Policy(words, model, strength=1, condition=0)
    blocked = np.ones((len(words), 2, len(words)))
    solver = Solver(
        words, lazy=True, blocked=blocked, cache_calls=True, early_joins=True
    )
    result = solve_indexed(
        solver, policy, ("2 3", "3 8"), ("(3 4)", "(8 9 10)"), attempts=120, joins=0.5
    )
    assert result["termination"] == "found"
    assert (
        result["early_joined"]
        and result["early_join_attempts"] <= result["join_attempts"]
    )
    assert result["attempts"] <= 120


def test_early_join_guards_and_disabled_output():
    with pytest.raises(ValueError, match="lazy"):
        Solver([INC], early_joins=True)
    solver = Solver([INC], lazy=True, early_joins=True)
    args = (("7",), ("9",))
    with pytest.raises(ValueError, match="reserve"):
        solver.solve(*args, attempts=100)
    with pytest.raises(ValueError, match="reserve"):
        solver.solve(*args, attempts=100, joins=0.5, forward_fraction=0.75)
    plain = Solver([INC], lazy=True).solve(*args, attempts=10, joins=0.5)
    tiny = solver.solve(*args, attempts=10, joins=0.5)
    assert tiny.pop("early_join_attempts") == 0 and not tiny.pop("early_joined")
    assert tiny == plain


@pytest.mark.parametrize("probe", [False, True])
def test_early_decision_accept_reject_and_exception(probe):
    data = (("7 11", "22 43"), ("19", "66"))
    opts = {"attempts": 103, "joins": 0.5}
    s = Solver(
        [INC, ADD] + [LITERAL] * 15,
        lazy=True,
        cache_calls=True,
        early_joins=True,
        probe_types=probe,
    )
    eager = s.solve(*data, **opts)
    assert eager["early_joined"]
    proposals = []

    def decline(program, actions):
        proposals.append((program, actions))
        return False

    checkpoints = []
    later = s.solve(
        *data, **opts, accept_early=decline, complete_early=checkpoints.append
    )
    assert len(checkpoints) == 1
    assert s.solve(*data, **opts, complete_early=checkpoints.append) == eager
    assert len(checkpoints) == 1
    assert proposals == [(eager["program"], eager["actions"])]
    assert not later["early_joined"]
    assert later["early_join_attempts"] == eager["early_join_attempts"]
    assert later["early_join_attempts"] <= later["join_attempts"] <= 51
    assert eager["attempts"] < later["attempts"] <= 103
    assert_replays(later, *data)

    def fail(*args):
        raise RuntimeError("bad judge")

    with pytest.raises(RuntimeError, match="bad judge"):
        s.solve(*data, **opts, accept_early=fail)
    assert s.solve(*data, **opts, accept_early=lambda *args: True) == eager
    assert s.solve(*data, **opts) == eager
    with pytest.raises(ValueError, match="early joins"):
        Solver([INC]).solve(*data, **opts, accept_early=decline)


def test_early_completion_can_resume_stop_or_raise():
    solver = Solver([INC, ADD._replace(cost=2)], lazy=True, early_joins=True)
    data = (("10", "25", "30"), ("203", "503", "603"))
    opts = {"attempts": 1000, "joins": 0.1}
    ordinary = solver.solve(*data, **opts)
    proposals = []
    assert solver.solve(*data, **opts, complete_early=proposals.append) == ordinary
    (fit,) = proposals
    assert fit.kind == OutputFit.SINGLE
    assert (fit.a, fit.offset, fit.denominator) == (20, 3, 1)
    final = OutputFit()
    row = solver.solve(*data, **opts, complete_early=lambda fit: True, output_fit=final)
    assert row["termination"] == "stopped" and row["program"] is None
    assert final.kind == 0
    assert row["attempts"] == 180 + row["early_join_attempts"] < ordinary["attempts"]

    def fail(fit):
        raise RuntimeError("failed subsearch")

    with pytest.raises(RuntimeError, match="failed subsearch"):
        solver.solve(*data, **opts, complete_early=fail)
    with pytest.raises(ValueError, match="early joins"):
        Solver([INC]).solve(*data, **opts, complete_early=fail)
    assert solver.solve(*data, **opts) == ordinary
