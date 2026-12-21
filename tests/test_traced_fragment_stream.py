import json
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.traced_fragments import run, stream
from experiments.traced_fragments.policy import Policy
from experiments.traced_fragments.words import vocabulary


def task(name, outputs=("4", "9")):
    return SimpleNamespace(
        behaviour=name, split="train", inputs=("2", "3"), outputs=outputs
    )


def test_schedule_groups_duplicate_solutions_and_excludes_tune(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "tuning", lambda k: k == "i0@a")
    data = [task(f"i{i}@a") for i in range(14)] + [task("i2@b")]
    sources = tmp_path / "sources.jsonl"
    codes = ["x", "x # copy of tune", "y", "y # copy", *map(str, range(10))]
    sources.write_text(
        "".join(
            json.dumps({"id": f"i{i}", "group": "test", "solution": s}) + "\n"
            for i, s in enumerate(codes)
        )
    )

    def stages(seed):
        return {
            t.behaviour: j
            for j, batch in stream.batches(data, sources, seed=seed)
            for t in batch
        }

    a = stages(1)
    assert a == stages(1) and a != stages(2)
    assert set(a) == {t.behaviour for t in data[2:]}
    assert a["i2@a"] == a["i2@b"] == a["i3@a"]
    data[0].split = "dev"
    with pytest.raises(ValueError, match="training"):
        stream.batches(data, sources, seed=0)


def test_refit_separates_problems_using_shown_pairs():
    words = vocabulary()
    a, b = task("a"), task("b", ("-2", "-3"))
    paths = [(a, ("copy-0", "sq")), (b, ("copy-0", "neg"))]
    words, model, record = stream.refit(paths * 10, words)
    index = record["word_names"].index
    policy = Policy(words, model, strength=1, condition=1)
    for t, (_, op) in paths:
        prices = policy(t.inputs, t.outputs)
        assert prices[index(op)] < prices[index("sq" if op == "neg" else "neg")]


@pytest.mark.parametrize("feedback", ["submitted", "verified", "fixed"])
def test_first_submission_precedes_each_update(tmp_path, monkeypatch, feedback):
    # A wrong fit can teach a later batch in submitted mode only.
    data = [task("wrong"), task("right"), task("unsolved"), task("last")]
    out = tmp_path / "final.npz"
    args = SimpleNamespace(
        stream=True,
        feedback=feedback,
        stream_library=0,
        lazy=True,
        save_stream=out,
        strength=1,
        condition=1,
    )
    monkeypatch.setattr(run, "CONFIG", args)
    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(words=vocabulary()))
    monkeypatch.setattr(run, "POLICY", None)
    monkeypatch.setattr(run, "Solver", lambda words, **kw: SimpleNamespace(words=words))
    monkeypatch.setattr(
        run,
        "ProcessPoolExecutor",
        lambda *a, **kw: nullcontext(SimpleNamespace(map=map)),
    )
    seen = []

    def submit(t):
        seen.append((t.behaviour, run.POLICY is not None))
        return {
            "program": None if t.behaviour == "unsolved" else ("sq",),
            "actions": ("copy-0", "sq"),
            "solved": t.behaviour == "right",
        }

    monkeypatch.setattr(run, "solve_one", submit)
    meta = {"updates": []}
    rows = list(run.solve_batches([(0, data[:1]), (1, data[1:3]), (4, data[3:])], meta))
    assert [r["stream_stage"] for r in rows] == [0, 1, 1, 4]
    assert seen == [
        ("wrong", False),
        ("right", feedback == "submitted"),
        ("unsolved", feedback == "submitted"),
        ("last", feedback != "fixed"),
    ]
    if feedback == "fixed":
        assert not meta["updates"] and not out.exists()
    else:
        assert meta["stream_model_sha256"] == run.sha256(out)
        wanted = [(data[1], ("copy-0", "sq"))]
        if feedback == "submitted":
            wanted.insert(0, (data[0], ("copy-0", "sq")))
        _, expected, info = stream.refit(wanted, vocabulary())
        assert meta["updates"][-1]["training_sha256"] == info["training_sha256"]
        with np.load(out) as archive:
            np.testing.assert_array_equal(archive["weight"], expected["weight"])


@pytest.mark.parametrize(
    "args",
    [
        ["--slice", "all"],
        ["--slice", "tune"],
        ["--slice", "mine", "--counterexamples"],
        ["--slice", "mine", "--model", "old"],
    ],
)
def test_stream_only_on_fresh_mining_tasks(args, monkeypatch, capsys):
    monkeypatch.setattr(
        run.sys,
        "argv",
        ["run", "input", "output", "--attempts", "10", "--stream", "groups", *args],
    )
    with pytest.raises(SystemExit):
        run.main()
    assert "--stream requires" in capsys.readouterr().err


def test_source_outside_payload_can_link_two_tasks(tmp_path, monkeypatch):
    monkeypatch.setattr(stream, "tuning", lambda name: name == "Q_I@a")
    path = tmp_path / "sources.jsonl"
    path.write_text(
        '{"group":"kodcode","id":"Q_I","solution":"x"}\n'
        '{"group":"kodcode","id":"Q_C","solution":"y"}\n'
        '{"group":"other","id":"R","solution":"y"}\n'
    )
    with pytest.warns(UserWarning, match="missing"):
        batches = stream.batches(
            [task("Q_I@a"), task("R@b"), task("other@t")], path, seed=0
        )
    assert [t.behaviour for _, ts in batches for t in ts] == ["other@t"]


def test_marginal_fit_skips_conditional_features(monkeypatch):
    monkeypatch.setattr(
        stream, "features", lambda *args: pytest.fail("unexpected feature call")
    )
    words, model, _ = stream.refit(
        [(task("a"), ("copy-0", "sq"))], vocabulary(), conditional=False
    )
    assert set(model) == {"prior"}
    policy = Policy(words, model, strength=1, condition=1)
    assert len(policy((), ())) == len(words)
