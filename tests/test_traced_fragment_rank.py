import numpy as np
import pytest

from experiments.traced_fragments.rank import descriptors, fit, pick
from experiments.traced_fragments.words import vocabulary


def test_ranking_uses_program_evidence_and_learns_only_on_eligible_mixed_rows():
    words = vocabulary()
    a = {
        "actions": ["copy-0", "last"],
        "program": ["dup", "last"],
        "cost": 10,
        "attempts": 5,
        "solved": False,
    }
    b = {
        "actions": ["copy-0", "sum"],
        "program": ["dup", "sum"],
        "cost": 10,
        "attempts": 6,
        "solved": True,
    }
    c = {**b, "solved": False}
    options = [a, b]
    assert pick(options, words, None) == 0
    x = descriptors(options, words)
    assert np.array_equal(x, descriptors([a, c], words))
    rows = [
        {"behaviour": "kept", "solved": False, "candidates": options},
        {"behaviour": "ungraded", "solved": None, "candidates": options},
        {"behaviour": "held-back", "solved": False, "candidates": options},
        {"behaviour": "uniform", "solved": False, "candidates": [a, c]},
    ]
    w, n, k = fit(rows, {"kept", "uniform", "ungraded"}, words, 5)
    assert (n, k) == (1, 1)
    assert pick([a, c], words, w) == 1


@pytest.mark.parametrize("split", ["mine", "tune", "all", "world-dev"])
def test_only_training_alternatives_get_graded(monkeypatch, split):
    from types import SimpleNamespace

    from experiments.traced_fragments import run

    choices = [
        {"program": (a,), "actions": (a,), "cost": 8, "attempts": k}
        for k, a in enumerate(("inc", "dec"), 1)
    ]

    def search(inputs, outputs, **kwargs):
        assert (inputs, outputs) == (("3",), ("4",))
        return {**choices[0], "termination": "found", "candidates": choices}

    seen = []

    def grade(program, task, **kwargs):
        seen.append(program)
        return SimpleNamespace(shown=True, solved=program == ("inc",))

    monkeypatch.setattr(
        run,
        "CONFIG",
        SimpleNamespace(
            slice=split,
            attempts=10,
            fits=2,
            joins=0,
            trace=False,
            solve_ms=None,
            timed_joins=False,
            indexed=False,
        ),
    )
    monkeypatch.setattr(
        run, "SOLVER", SimpleNamespace(words=vocabulary(), solve=search)
    )
    monkeypatch.setattr(run, "grade", grade)
    cleared = []
    monkeypatch.setattr(
        run, "run_body", SimpleNamespace(cache_clear=lambda: cleared.append(len(seen)))
    )
    tags = (
        ("mbpp", "traced", "hand-written", "steps-2")
        if split != "world-dev"
        else ("mbpp", "test")
    )
    task = SimpleNamespace(
        inputs=("3",), outputs=("4",), behaviour="mbpp-mock", tags=tags, length=4
    )
    row = run.solve_one(task)
    assert row["solved"] is True
    assert seen == ([("inc",), ("dec",)] if split == "mine" else [("inc",)])
    assert cleared == [0, len(seen)]
    assert all(("solved" in c) == (split == "mine") for c in row["candidates"])


def test_delay_only_learns_from_verified_mining_winners():
    from experiments.traced_fragments.rank import fit_effects

    rows = [
        {"behaviour": "win", "solved": True, "contrasts": [[[1, 0], [0, 1]]]},
        {"behaviour": "wrong", "solved": False, "contrasts": [[[0, 1], [1, 0]]]},
        {"behaviour": "other", "solved": True, "contrasts": [[[0, 1], [1, 0]]]},
    ]
    weights, n, k = fit_effects(rows, {"win", "wrong"}, 1)
    assert (n, k) == (1, 1)
    assert np.dot(weights, [1, 0, 1]) == pytest.approx(0)
    assert np.dot(weights, [0, 1, 1]) > 0
    with pytest.raises(ValueError):
        fit_effects(rows, {"wrong"}, 1)
