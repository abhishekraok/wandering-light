"""Extending a forward search should be equivalent to picking the limit in advance."""

import json
import sys

import pytest

from experiments.traced_fragments import run, work
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import Word

MENU = [
    Word("inc", "i", 6, ("1", "add"), False),
    Word("add", "ii", 6, ("add",), True),
    Word("pack", "i", 5, ("quote",), False),
]
START = ("1", "2")


@pytest.mark.parametrize("joins", [0, 0.1])
@pytest.mark.parametrize("delay", [False, True])
def test_extension_reuses_exact_prefix_and_updates_reserve(joins, delay):
    options = {
        "lazy": True,
        "cache_calls": True,
        "delay_by_type": delay,
        "refine_joins": bool(joins),
    }
    stock = Solver(MENU, **options)

    def search(target, limit, cutoff=None):
        solver = (
            stock
            if cutoff is None
            else Solver(MENU, extension=(4 * limit, cutoff), **options)
        )
        return solver.solve(START, target, attempts=limit, joins=joins)

    reached = budget = late = joined = False
    for limit in (20, 30, 60, 100):
        for target in (
            ("2", "3"),
            ("6", "12"),
            ("18", "35"),
            ("13", "20"),
            ("900", "5"),
            ("(1)", "(2)"),
        ):
            short = search(target, limit)
            long = search(target, 4 * limit)
            trial = search(target, limit, 0)
            assert not trial.pop("extended")
            prefix = trial.pop("prefix_executions")
            assert trial == short
            if prefix is None:
                assert short == long
                continue
            reached = True
            assert prefix > 0
            for threshold, expected in ((prefix - 1, short), (prefix, long)):
                trial = search(target, limit, threshold)
                assert trial.pop("extended") == (threshold == prefix)
                assert trial.pop("prefix_executions") == prefix
                assert trial == expected
            budget |= long["termination"] == "budget"
            late |= long["termination"] == "found" and long["attempts"] > limit
            joined |= long["joined"]
    assert reached and budget and late
    assert joined == bool(joins)


def test_cutoff_includes_work_at_the_end_of_practice(tmp_path):
    path = tmp_path / "practice.rows.jsonl"
    path.write_text(
        "".join(
            json.dumps({"attempts": n, "join_attempts": j, "executions": e}) + "\n"
            for n, j, e in [
                (1, 0, 1),
                (94, 4, 30),
                (90, 0, 20),
                (100, 10, 60),
                (95, 5, 70),
                (98, 8, 40),
                (90, 1, 0),
            ]
        )
    )
    assert work.extension_cutoff(path, 90) == 30
    with pytest.raises(ValueError, match="no practice rows"):
        work.extension_cutoff(path, 100)


def test_extension_requires_a_larger_forward_reserve():
    with pytest.raises(ValueError, match="lazy"):
        Solver(MENU, extension=(50, 5))
    with pytest.raises(ValueError, match="early joins"):
        Solver(MENU, lazy=True, early_joins=True, extension=(50, 5))
    for maximum, cutoff, joins in (
        (30, 10, 0),
        (40, -1, 0),
        (40, 8, 0.05),
        (40, 8, 1.0),
    ):
        with pytest.raises(ValueError):
            Solver(MENU, lazy=True, extension=(maximum, cutoff)).solve(
                START, ("9", "10"), attempts=30, joins=joins
            )


@pytest.mark.parametrize(
    "flags",
    [
        ("--extend-to", "80"),
        ("--extension-cutoff", "3"),
        (
            "--extend-to",
            "80",
            "--extension-cutoff",
            "3",
            "--early-joins",
            "--joins",
            ".1",
        ),
    ],
)
def test_invalid_extension_configuration_fails_before_search(
    monkeypatch, capsys, flags
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run",
            "practice",
            "out",
            "--slice",
            "all",
            "--attempts",
            "20",
            "--lazy",
            *flags,
        ],
    )
    with pytest.raises(SystemExit):
        run.main()
    assert "exten" in capsys.readouterr().err
