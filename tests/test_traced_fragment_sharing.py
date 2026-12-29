import sys
from types import SimpleNamespace

import pytest

from experiments.traced_fragments import run, sharing, stream
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_pbe_eval import _matches


def menu(name):
    return Solver([w for w in vocabulary() if w.name == name])


def answer(path, work, price=30):
    return {
        "program": path,
        "actions": (),
        "cost": price,
        "attempts": work,
        "termination": "budget" if path is None else "found",
        "search_seconds": 0,
        "search_cpu_seconds": 0,
    }


def revise(solver, inputs, outputs, rows):
    group = [(i, stream.Shown("", "", inputs, y)) for i, y in enumerate(outputs)]
    sharing.revise_group(solver, lambda x, y: [6], group, rows, 100, run._agrees)


def test_no_chaining_even_when_both_programs_change():
    solver = menu("inc")
    inc = solver.words[0].body
    second = inc + inc + ("dup", "drop")
    rows = [answer(inc, 1), answer(second, 2), answer(None, 100)]
    revise(solver, ("2", "4"), [("3", "5"), ("4", "6"), ("5", "7")], rows)
    assert rows[1]["program"] == inc + inc
    assert rows[2]["program"] == second + inc
    assert rows[2]["shared"] == [{"answer": 1}]
    assert rows[2]["independent"]["program"] is None
    assert rows[2]["attempts"] == 100
    assert rows[2]["shared_executions"] >= rows[2]["shared_attempts"] > 0


def test_replay_expanded_program_before_replacing():
    solver = menu("inc")
    inc = solver.words[0].body
    for donor, work, price in [(inc, 2, 30), (inc, 1, 9), ((), 1, 30)]:
        original = inc + inc + ("dup", "drop")
        rows = [answer(donor, work), answer(original, 2, price)]
        revise(solver, ("2", "4"), [("3", "5"), ("4", "6")], rows)
        assert rows[1]["program"] == original
        assert "shared" not in rows[1]


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (("7", "9"), "11"),  # sum minus the left input
        (("-7", "-9"), "-11"),  # left input minus sum
        (("14", "18"), "22"),  # sum minus difference
    ],
)
def test_operands_are_compiled_at_their_own_stack_depth(target, expected):
    solver = menu("sub")
    rows = [
        answer(menu("add").words[0].body, 1),
        answer(solver.words[0].body, 1),
        answer(None, 100),
    ]
    revise(solver, ("3 7", "4 9"), [("10", "13"), ("-4", "-5"), target], rows)
    assert _matches(rows[2]["program"], "6 11", expected)


def test_grouping_and_grading_are_separated(monkeypatch):
    solver = menu("inc")
    inc = solver.words[0].body
    monkeypatch.setattr(run, "SOLVER", solver)
    monkeypatch.setattr(run, "POLICY", lambda x, y: [6])
    monkeypatch.setattr(
        run, "CONFIG", SimpleNamespace(attempts=100, share_answers=True)
    )

    def request(name, xs, ys, hidden):
        return SimpleNamespace(
            behaviour=name,
            tags=("traced", "test", "family", "steps-2"),
            inputs=xs,
            outputs=ys,
            held_out_inputs=("10",),
            held_out_outputs=(hidden,),
        )

    def solve(question, *, submit_only):
        assert submit_only and question.behaviour == "" and question.split == ""
        assert not hasattr(question, "held_out_inputs")
        path = inc if question.outputs == ("3", "5") else None
        return answer(path, 1 if path else 100) | {
            "graded": False,
            "submitted": path is not None,
        }

    monkeypatch.setattr(run, "solve_one", solve)
    pool = SimpleNamespace(map=lambda fn, args, **kwargs: map(fn, args))
    tasks = [
        request("target", ("2", "4"), ("4", "6"), "12"),
        request("other", ("4", "2"), ("6", "4"), "12"),
        request("donor", ("2", "4"), ("3", "5"), "0"),
    ]
    a, other, donor = list(run._batch_results(pool, tasks))
    assert a["program"] == inc + inc and a["solved"]
    assert a["shared"] == [{"answer": 2}]
    assert not donor["solved"]
    assert not other["solved"] and other["program"] is None
    tasks[0].held_out_outputs = ("42",)
    tasks[2].held_out_outputs = ("11",)
    b, _, donor = list(run._batch_results(pool, tasks))
    assert b["program"] == a["program"] and b["shared"] == a["shared"]
    assert not b["solved"] and donor["solved"]


@pytest.mark.parametrize(
    "flags", [["--slice", "mine"], ["--solve-ms", "100"], ["--fits", "2"]]
)
def test_batch_sharing_needs_independent_attempt_limits(monkeypatch, capsys, flags):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "payload",
            "out",
            "--attempts",
            "100",
            "--slice",
            "all",
            "--share-answers",
            *flags,
        ],
    )
    with pytest.raises(SystemExit):
        run.main()
    assert "--share-answers needs" in capsys.readouterr().err
