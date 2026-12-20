import pytest

from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import expand_path, vocabulary
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


@pytest.fixture(scope="module")
def solver():
    return Solver()


@pytest.mark.parametrize(
    ("inputs", "outputs"),
    [
        (("1 3 8", "3 1 4", "2 8 -7"), ("4", "4", "10")),
        (("4 (5 4 -6 3)", "5 (6 2 -1)"), ("(9 8 -2 7)", "(11 7 4)")),
        (("4 8", "3 5", "2 9", "1 7", "10 3", "4 1"), ("4", "3", "2", "1", "3", "1")),
        (("(8 1 5)", "(3 6 7)", "(3 6 8)"), ("(1 5 8)", "(3 6 7)", "(3 6 8)")),
        (("0 -1", "3 -2"), ("0", "3")),
    ],
)
def test_fragment_replay_on_every_example(solver, inputs, outputs):
    result = solver.solve(inputs, outputs, attempts=5000)
    assert result["termination"] == "found"
    for given, wanted in zip(inputs, outputs, strict=True):
        actual, _ = run_program(result["program"], parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)


def test_native_tables_retain_all_keys_and_resolve_fingerprint_collisions(tmp_path):
    from pathlib import Path

    from experiments.learned_words.beam import compile_native

    include = (
        Path(__file__).resolve().parents[1] / "experiments/traced_fragments/table.hpp"
    )
    source = tmp_path / "check.cpp"
    source.write_text(
        f'#include "{include}"\n'
        + r"""
extern "C" int check() {
    IdTable table;
    if (table.find(0)) return 1;
    // Same fingerprint, two different columns. A failed VM transition and
    // the integer -1 must both be storable, even across several resizes.
    table.emplace(0, 5);
    table.emplace(0, 7);
    table.emplace(UINT64_MAX, UINT32_MAX);
    for (std::uint32_t i = 1; i < 50000; ++i) table.emplace(std::uint64_t{i} << 32, i);
    for (std::uint32_t i = 1; i < 50000; ++i) {
        auto entry = table.find(std::uint64_t{i} << 32);
        if (!entry || entry->second != i) return 2;
    }
    if (table.find(0, [](auto i) { return i == 3; })) return 3;
    for (unsigned target : {5u, 7u}) {
        auto entry = table.find(0, [&](auto i) { return i == target; });
        if (!entry || entry->second != target) return 4;
    }
    auto bad = table.find(UINT64_MAX);
    if (!bad || bad->second != UINT32_MAX) return 5;
    return table.size() == 50002 ? 0 : 6;
}
"""
    )
    assert compile_native(source).check() == 0


def test_search_repeats_and_spends_attempts(solver):
    def run():
        return solver.solve(("2", "4"), ("12", "19"), attempts=19)

    result = run()
    assert result == run()
    assert result["attempts"] == 19
    assert result["termination"] == "budget"


def test_only_word_costs_change_the_order(solver):
    words = vocabulary()
    # Two shown fits: the sum and the product.
    for name in ("add", "mul"):
        costs = [1 if w.name == name else 10 for w in words]
        result = solver.solve(("2 2", "0 0"), ("4", "0"), costs=costs, attempts=200)
        assert result["actions"][-1] == name


def test_fragment_routing_and_underflow():
    words = vocabulary()
    assert len({w.name for w in words}) == len(words)
    n = len(words)
    sub = next(i for i, w in enumerate(words) if w.name == "sub")
    program, _ = expand_path([n + 1, n + 2, n + 1, sub, sub], words, 3)
    actual, _ = run_program(program, parse_stack("9 5 7", basis=BASIS))
    assert actual == parse_stack("1", basis=BASIS)
    with pytest.raises(ValueError, match="underflow"):
        expand_path([sub], words, 1)


def test_learned_costs_and_feature_symmetry():
    import numpy as np

    from experiments.traced_fragments.policy import Policy, features

    words = vocabulary()
    inp = ("4 (5 4 -6 3)", "5 (6 2 -1)")
    out = ("(9 8 -2 7)", "(11 7 4)")
    x = features(inp, out)
    np.testing.assert_allclose(features(inp[::-1], out[::-1]), x)
    np.testing.assert_allclose(features(("(5 4 -6 3) 4", "(6 2 -1) 5"), out), x)
    model = {
        "prior": np.zeros(len(words)),
        "center": 0,
        "scale": 1,
        "weight": np.zeros((len(x), len(words))),
    }
    model["weight"][0, 0] = 10
    prices = Policy(words, model, strength=1, condition=1)(inp, out)
    assert min(prices) == prices[0] < prices[1]
    policy = Policy(words, model, strength=1, condition=1)
    for given, wanted in [("[ ]", "[ 5 ]"), ("[ 1 ]", "[ 2 3 ]")]:
        assert policy([given], [wanted]) == [w.cost for w in words]
    assert Policy(words, model, strength=0, condition=1)(inp, out) == [
        w.cost for w in words
    ]


def test_only_solved_nontuning_train_programs_can_teach(tmp_path):
    import json
    from types import SimpleNamespace

    from experiments.learned_words.run import tuning
    from experiments.traced_fragments.policy import training_rows

    names = [str(i) for i in range(100)]
    accepted, failed, dev = [s for s in names if not tuning(s)][:3]
    held = next(s for s in names if tuning(s))
    names = [accepted, failed, dev, held]
    path = tmp_path / "rows.jsonl"
    path.write_text(
        "".join(
            json.dumps({"behaviour": n, "solved": n != failed, "actions": ["sum"]})
            + "\n"
            for n in [*names, accepted]
        )
    )
    tasks = [
        SimpleNamespace(behaviour=n, split="dev" if n == dev else "train")
        for n in names
    ]
    assert list(training_rows(tasks, [path])) == [(tasks[0], {"sum": 1})]


def test_dot_is_only_defined_in_one_orientation_on_unequal_lengths():
    solver = Solver([w for w in vocabulary() if w.name == "dot"])
    inputs, outputs = ("(2) (3 4)", "(4 1) (5 6 7)"), ("6", "26")
    result = solver.solve(inputs, outputs, attempts=10)
    assert result["actions"] == ("copy-1", "copy-0", "dot")
    for given, wanted in zip(inputs, outputs, strict=True):
        actual, _ = run_program(result["program"], parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)


@pytest.mark.parametrize(
    ("elapsed", "result"), [(0.005, True), (0.021, False), (0.022, False)]
)
def test_solve_budget_charges_inference_and_rejects_late_answers(
    monkeypatch, elapsed, result
):
    from types import SimpleNamespace

    from experiments.traced_fragments import run

    task = SimpleNamespace(
        inputs=("2",),
        outputs=("3",),
        behaviour="mock",
        tags=("mbpp", "traced", "hand-written", "steps-1"),
    )
    config = SimpleNamespace(
        slice="tune",
        attempts=10,
        fits=1,
        joins=0,
        trace=False,
        solve_ms=20,
        timed_joins=False,
        indexed=False,
    )
    calls = []

    def search(*args, seconds, **kwargs):
        calls.append(seconds)
        return {"program": ("inc",), "termination": "found"}

    def grade(*args, **kwargs):
        assert result
        return SimpleNamespace(solved=True, shown=True)

    # A slow policy can itself exhaust the entire allowance.
    policy_time = 0.021 if elapsed == 0.022 else 0.003
    clock = iter((0, policy_time, elapsed))
    monkeypatch.setattr(run, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    monkeypatch.setattr(run, "CONFIG", config)
    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=search))
    monkeypatch.setattr(run, "grade", grade)
    row = run.solve_one(task)
    assert row["solved"] is result
    assert calls == ([] if policy_time > 0.020 else [pytest.approx(0.017)])
    if not result:
        assert row["termination"] == "time_budget"
        assert row["program"] is None


def test_intermediate_goals_replay_only_proper_fragments():
    from dataclasses import make_dataclass

    from experiments.traced_fragments.policy import subgoals

    task = make_dataclass("Examples", ["inputs", "outputs"])(
        ("1 2", "2 4"), ("9", "36")
    )
    actions = ["copy-1", "copy-0", "add", "sq"]
    ((subtask, counts),) = subgoals(task, actions, vocabulary())
    assert subtask.outputs == ("[ 3 ]", "[ 6 ]")
    assert counts == {"copy-1": 1, "copy-0": 1, "add": 1}


@pytest.mark.parametrize(
    ("name", "inputs", "outputs"),
    [
        ("where-eq?", ("(7 2 7) 7", "(5 3 3) 3"), ("(0 2)", "(1 2)")),
        ("filter-member", ("(7 2 7) (2 6)", "(5 3 3) (3 1)"), ("(2)", "(3 3)")),
        ("at-even?", ("(2 1 4)", "(7 8 1 3)"), ("(2 4)", "(7 1)")),
        ("if-odd-sq", ("(2 1 3)", "(7 8 1 3)"), ("(2 1 9)", "(49 8 1 9)")),
    ],
)
def test_lifted_quotations(name, inputs, outputs):
    words = vocabulary(lift=True)
    assert len({w.name for w in words}) == len(words)
    result = Solver([w for w in words if w.name == name]).solve(
        inputs, outputs, attempts=30
    )
    assert result["actions"][-1] == name
    for given, wanted in zip(inputs, outputs, strict=True):
        actual, _ = run_program(result["program"], parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)


def test_untrained_words_retain_fixed_costs_when_the_library_changes():
    import json

    import numpy as np

    from experiments.traced_fragments.policy import Policy

    model = {"prior": np.zeros(1), "metadata": json.dumps({"word_names": ["inc"]})}
    words = vocabulary(lift=True)
    costs = Policy(words, model, strength=1, condition=0)(None, None)
    assert costs == [3 if w.name == "inc" else w.cost for w in words]


def test_risk_discount_deduplicates_and_ignores_nonsolutions(tmp_path):
    import json
    from types import SimpleNamespace

    import numpy as np

    from experiments.learned_words.run import tuning
    from experiments.traced_fragments.policy import failure_odds

    name = next(str(i) for i in range(100) if not tuning(str(i)))
    tasks = [SimpleNamespace(behaviour=name, split="train")]

    def row(ops, good, shown=True):
        return json.dumps(
            {"behaviour": name, "actions": ops, "shown": shown, "solved": good}
        )

    rows = [
        row(["sq", "sq"], True),
        row(["sq", "sq"], True),
        row(["inc"], False),
        row(["dec"], False, False),
    ]
    path = tmp_path / "fits.jsonl"
    path.write_text("\n".join(rows))
    words = vocabulary()
    result = dict(
        zip(
            [w.name for w in words],
            failure_odds(tasks, [path, path], words),
            strict=True,
        )
    )
    assert result["inc"] == pytest.approx(np.log(6 / 5))
    assert result["sq"] == pytest.approx(-result["inc"])
    assert result["dec"] == 0
