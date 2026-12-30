from types import SimpleNamespace

import pytest

from experiments.traced_fragments import practice, run
from experiments.traced_fragments.words import vocabulary

MEAN = ["copy-0", "sum", "copy-0", "len", "div"]


def request(name):
    return SimpleNamespace(behaviour=name, inputs=("(5 7 9)",), outputs=("7",))


def answer(name, *, solved=True, joined=False, attempts=9):
    return {
        "behaviour": name,
        "solved": solved,
        "joined": joined,
        "attempts": attempts,
        "executions": 2,
        "shown": True,
        "program": ["sum"] if not solved else ["dup", "sum", "swap", "len", "div"],
        "actions": MEAN if solved else ["copy-0", "sum"],
    }


def test_student_gets_only_unfinished_requests_and_retires_local_names():
    rows = [
        answer("yes", joined=True),
        answer("rejected", solved=False, joined=True),
        answer("also"),
        answer("wrong", solved=False),
        answer("blank", solved=False) | {"program": None, "actions": None},
        answer("early", solved=False, attempts=8) | {"program": None, "actions": None},
        answer("last"),
        {"behaviour": "unknown", "solved": None},
    ]
    tasks = [request(row["behaviour"]) for row in rows]
    meta = {}

    def solve(pending, words, model):
        assert pending == [tasks[1], tasks[4]]
        assert len(model["prior"]) == len(words)
        assert meta["handoff"]["extra"][0]["uses"] == 3
        assert meta["handoff"]["extra"][0]["word"].name == "learn-0"
        yield answer("rejected", attempts=4) | {"actions": ["copy-0", "learn-0"]}
        yield {
            "behaviour": "blank",
            "attempts": 1,
            "solved": None,
            "termination": "timeout",
        }

    out = practice.finish(
        tasks,
        iter(rows),
        vocabulary(lift=True),
        forward=9,
        limit=4,
        meta=meta,
        solve=solve,
    )
    assert [x["behaviour"] for x in out] == [t.behaviour for t in tasks]
    assert out[0]["checked_exit"]["solved"] is True
    r = out[1]
    assert r["solved"] and not r["checked_exit"]["solved"]
    assert r["prefix"]["program"] == r["checked_exit"]["program"] == ["sum"]
    assert r["actions"] == MEAN
    assert r["student_actions"] == ["copy-0", "learn-0"]
    assert r["program"] == answer("rejected")["program"]
    assert r["attempts"] == 13 and r["executions"] == 4
    assert out[4]["solved"] is None and out[4]["attempts"] == 10
    assert out[-1]["solved"] is None


@pytest.mark.parametrize(("limit", "success"), [(0, True), (4, False)])
def test_labeled_prefix_survives_no_fit(limit, success):
    rows = [
        answer("first", solved=success, joined=True),
        answer("second", solved=False, joined=True),
    ]
    out = practice.finish(
        [request("first"), request("second")],
        rows,
        vocabulary(lift=True),
        forward=9,
        limit=limit,
        meta={},
        solve=None,
    )
    assert out[0]["checked_exit"]["solved"] is success
    assert not out[1]["checked_exit"]["solved"]


@pytest.mark.parametrize(
    "flags",
    [
        "--slice tune",
        "--slice mine",
        "--slice mine --selective-verification --counterexamples",
        "--slice mine --selective-verification --indexed",
        "--slice mine --selective-verification --model unused.npz",
        "--slice mine --selective-verification --early-joins",
        "--slice mine --selective-verification --solve-ms 50",
    ],
)
def test_student_requires_one_verified_training_pass(monkeypatch, capsys, flags):
    args = (
        "run input output --attempts 100 --lazy --lift --joins 0.1 --student-attempts 5"
    )
    monkeypatch.setattr(run.sys, "argv", args.split() + flags.split())
    with pytest.raises(SystemExit):
        run.main()
    assert "--student-attempts" in capsys.readouterr().err.split("error:")[-1]
