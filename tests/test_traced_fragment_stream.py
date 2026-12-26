import gzip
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
    chunks = stream.batches(data, sources, seed=1, vocabulary_size=8)
    assert [i for i, group in chunks] == [0, 2, 4, 8]
    assert [t.behaviour for _, group in chunks for t in group] == list(a)
    extended = {t.behaviour: j for j, batch in chunks for t in batch}
    assert extended["i2@a"] == extended["i2@b"] == extended["i3@a"]
    data[0].split = "dev"
    with pytest.raises(ValueError, match="training"):
        stream.batches(data, sources, seed=0)


def test_ridge_reproduces_batch_moments_and_ignores_input_reads():
    words = [w for w in vocabulary() if w.name in {"sq", "neg"}]
    learner = stream.Moments(words)
    a, b = task("a"), task("b", ("-2", "-3"))
    with pytest.raises(ValueError, match="empty"):
        learner.estimate()
    learner.observe(a, ["copy-0"])
    initial, meta = learner.estimate()
    np.testing.assert_allclose(np.exp(initial["prior"]), 0.5)
    learner.observe(a, ["copy-0", "sq", "sq"])
    learner.observe(b, ["copy-0", "neg"])
    model, after = learner.estimate()
    assert after["state_bytes"] == meta["state_bytes"]
    assert after["training_sha256"] != meta["training_sha256"]
    xs = np.stack([stream.features(t.inputs, t.outputs) for t in (a, a, b)])
    ys = np.array(
        [[w.name == name for w in words] for name in ("sq", "sq", "neg")], float
    )
    z = (xs - xs.mean(0)) / xs.std(0).clip(0.25)
    expected = (
        np.linalg.solve(
            z.T @ z / 3 + 0.05 * np.eye(z.shape[1]), z.T @ ys / (ys.sum(0) + 16)
        )
        * 0.5
    )
    np.testing.assert_allclose(model["weight"], expected, atol=1e-10)
    np.testing.assert_allclose(np.exp(model["prior"]), (ys.sum(0) + 1) / 5)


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
@pytest.mark.parametrize(
    ("ridge", "doubling", "final"),
    [
        (False, False, False),
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
    ],
)
def test_first_submission_precedes_each_update(
    tmp_path, monkeypatch, feedback, ridge, doubling, final
):
    # A wrong fit can teach a later batch in submitted mode only.
    data = [task("wrong"), task("right"), task("unsolved"), task("last")]
    out = tmp_path / "final.npz"
    args = SimpleNamespace(
        stream=True,
        feedback=feedback,
        stream_library=0,
        stream_ridge=ridge and feedback != "fixed",
        stream_doubling=doubling and feedback != "fixed",
        stream_final=final and feedback != "fixed",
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
    a, b = (8, 16) if args.stream_doubling else (1, 4)
    rows = list(run.solve_batches([(0, data[:1]), (a, data[1:3]), (b, data[3:])], meta))
    assert [r["stream_stage"] for r in rows] == [0, a, a, b]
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
        if final and feedback == "submitted":
            wanted.append((data[-1], ("copy-0", "sq")))
        if ridge:
            learner = stream.Moments(vocabulary())
            for t, actions in wanted:
                learner.observe(t, actions)
            expected, info = learner.estimate()
        assert ("final_update" in meta) == final
        with np.load(out) as archive:
            saved = json.loads(str(archive["metadata"]))
            assert saved["training_sha256"] == info["training_sha256"]
            np.testing.assert_array_equal(archive["weight"], expected["weight"])
            np.testing.assert_array_equal(archive["prior"], expected["prior"])


@pytest.mark.parametrize(
    "args",
    [
        ["--slice", "all"],
        ["--slice", "mine", "--stream-doubling"],
        ["--slice", "mine", "--stream-ridge", "--stream-final"],
        ["--slice", "mine", "--stream-final", "--save-stream", "out.npz"],
        ["--slice", "tune"],
        ["--slice", "mine", "--counterexamples"],
        ["--slice", "mine", "--counterexamples", "--feedback", "submitted"],
        ["--slice", "mine", "--counterexamples", "--feedback", "ungraded"],
        ["--slice", "mine", "--counterexamples", "--feedback", "fixed"],
        ["--slice", "tune", "--counterexamples", "--feedback", "verified"],
        ["--slice", "mine", "--model", "old"],
        ["--slice", "mine", "--stream-ridge", "--stream-library", "3"],
        ["--slice", "mine", "--stream-ridge", "--feedback", "fixed"],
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
    message = (
        "--stream-ridge learns" if "--stream-ridge" in args else "--stream requires"
    )
    if "--stream-doubling" in args:
        message = "--stream-doubling requires"
    if "--stream-final" in args:
        message = "--stream-final requires"
    assert message in capsys.readouterr().err


def test_export_from_a_stream_shorter_than_the_first_update(tmp_path, monkeypatch):
    out = tmp_path / "short.npz"
    args = SimpleNamespace(
        stream=True,
        feedback="submitted",
        stream_ridge=True,
        stream_doubling=True,
        stream_final=True,
        save_stream=out,
    )
    monkeypatch.setattr(run, "CONFIG", args)
    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(words=vocabulary()))
    monkeypatch.setattr(run, "ProcessPoolExecutor", lambda *a, **kw: nullcontext(None))
    row = {"program": ("sq",), "actions": ("copy-0", "sq"), "solved": False}
    monkeypatch.setattr(run, "_batch_results", lambda pool, batch: [row])
    meta = {"updates": []}
    stream_rows = run.solve_batches([(0, [task("first")])], meta)
    assert next(stream_rows)["stream_stage"] == 0
    assert not out.exists()
    assert not list(stream_rows)
    assert not meta["updates"]
    assert meta["stream_model_sha256"] == run.sha256(out)
    with np.load(out) as archive:
        saved = json.loads(str(archive["metadata"]))
        assert saved["training_sha256"] == meta["final_update"]["training_sha256"]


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


@pytest.mark.parametrize("limit", [0, 8])
def test_final_fit_can_ignore_grades(tmp_path, monkeypatch, limit):
    from experiments.traced_fragments import policy

    # The first submission wins even if a later, correct path is available.
    tasks = [task(n) for n in ("wrong", "ungraded", "tune", "empty", "dev")]
    tasks[-1].split = "dev"
    f = tmp_path / "rows.jsonl"
    f.write_text(
        "".join(
            json.dumps({"behaviour": n, "program": p, "actions": ["copy-0", op], **g})
            + "\n"
            for n, p, op, g in [
                ("wrong", ["neg"], "neg", {"solved": False}),
                ("wrong", ["sq"], "sq", {"solved": True}),
                ("ungraded", ["sq"], "sq", {}),
                ("empty", None, "neg", {}),
                ("tune", ["sq"], "sq", {}),
                ("dev", ["sq"], "sq", {}),
            ]
        )
    )
    source, out = tmp_path / "tasks", tmp_path / "model.npz"
    source.touch()
    monkeypatch.setattr(policy, "load", lambda _: tasks)
    monkeypatch.setattr(policy, "tuning", lambda n: n == "tune")

    def fit(rows, words, regularization):
        assert [(t.behaviour, c["neg"], c["sq"]) for t, c in rows] == [
            ("wrong", 1, 0),
            ("ungraded", 0, 1),
        ]
        return {"prior": np.ones(len(words))}

    monkeypatch.setattr(policy, "fit", fit)
    monkeypatch.setattr(
        policy.sys,
        "argv",
        [
            "policy",
            str(source),
            str(out),
            str(f),
            "--feedback",
            "submitted",
            "--library-size",
            str(limit),
        ],
    )
    policy.main()
    with np.load(out) as model:
        assert "failure" not in model.files
        assert json.loads(str(model["metadata"]))["config"]["feedback"] == "submitted"
        with pytest.raises(ValueError, match="risk pricing"):
            Policy(vocabulary(), model, strength=1, condition=1, risk=1)


def test_extension_uses_the_same_feedback_as_the_initial_fit(tmp_path, monkeypatch):
    from collections import Counter

    from experiments.traced_fragments import policy

    old, new = task("old"), task("new")
    monkeypatch.setattr(policy, "tuning", lambda _: False)
    extra = tmp_path / "extra.jsonl"
    extra.write_text(
        json.dumps(
            {
                "behaviour": "new",
                "program": ["neg"],
                "actions": ["copy-0", "neg"],
                "solved": False,
            }
        )
    )
    args = ([(old, Counter(sq=1))], [old, new], [extra], vocabulary())
    assert policy.extend_rows(*args)[1] == 0
    rows, added, scale = policy.extend_rows(*args, submitted=True)
    assert added == 1 and scale == 0.5
    assert rows[-1] == (new, {"neg": 0.5})


@pytest.mark.parametrize("ridge", [True, False])
def test_relational_stream_restores_an_invariant_predictor(tmp_path, ridge):
    from experiments.traced_fragments.policy import relation_features

    words = vocabulary()
    a = task("a", ("2", "3"))
    b = task("b", ("-2", "2"))
    b.inputs = ("2", "-2")
    renamed = task("also")
    renamed.inputs = ("-8", "50")
    renamed.outputs = ("50", "-8")
    np.testing.assert_array_equal(
        relation_features(b.inputs, b.outputs),
        relation_features(renamed.inputs, renamed.outputs),
    )
    assert relation_features(("1",), ("1 2",)) is None
    paths = [(a, ("copy-0", "abs")), (b, ("copy-0", "neg"))] * 10
    if ridge:
        state = stream.Moments(words, relational=True)
        for sample, actions in paths:
            state.observe(sample, actions)
        model, _ = state.estimate()
    else:
        _, model, _ = stream.refit(paths, words, relational=True)
    file = tmp_path / "predictor.npz"
    np.savez(file, **model)
    with np.load(file) as z:
        policy = Policy(words, dict(z), strength=1, condition=1)
    assert policy(b.inputs, b.outputs) == policy(renamed.inputs, renamed.outputs)
    assert policy(a.inputs, a.outputs) != policy(b.inputs, b.outputs)


def test_anonymous_features_compare_leaves_across_different_examples():
    from experiments.traced_fragments.policy import relation_features

    src = ("(1 2) 3", "(4 5) 6")
    a = relation_features(src, ("7", "7"))
    b = relation_features(src, ("7", "8"))
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(
        a, relation_features(("(8 9) -2", "(7 -3) 0"), ("25", "25"))
    )


def test_ridge_can_retire_temporary_function_ids_and_freeze_price_rows():
    words = vocabulary(lift=True)
    learner = stream.Moments(words, grow=(1, 48), relational=True)
    a = task("lists", ("(9 3)", "(6 2)"))
    a.inputs = ("(3 9)", "(2 6)")
    path = ["copy-0", "sort", "reverse"]
    for _ in range(6):
        learner.observe(a, path)
    model, record = learner.estimate()
    assert record["extra"][0]["pattern"] == ("reverse", ("sort", (0,)))
    assert record["word_names"][-1] == "learn-0"
    assert len(model["prior"]) == len(words) + 1
    frozen = model["weight"].copy()
    learner.observe(a, ["copy-0", "learn-0"])
    assert learner.stats.frequency[learner.stats.index["sort"]] == 7
    reference = stream.Moments(words, relational=True)
    for _ in range(7):
        reference.observe(a, path)
    assert (
        learner.estimate()[1]["training_sha256"]
        == reference.estimate()[1]["training_sha256"]
    )
    for _ in range(12):
        learner.observe(a, ["copy-0", "reverse", "sort"])
    _, later = learner.estimate()
    assert later["extra"][0]["pattern"] == ("sort", ("reverse", (0,)))
    assert record["extra"][0]["pattern"] != later["extra"][0]["pattern"]
    np.testing.assert_array_equal(model["weight"], frozen)


def test_counterexample_stream_accepts_explicit_verified_feedback(monkeypatch):
    monkeypatch.setattr(
        run.sys,
        "argv",
        [
            "run",
            "input",
            "output",
            "--attempts",
            "20",
            "--slice",
            "mine",
            "--stream",
            "sources",
            "--counterexamples",
            "--feedback",
            "verified",
        ],
    )

    def stop(args):
        raise RuntimeError("validated options")

    monkeypatch.setattr(run, "provenance", stop)
    with pytest.raises(RuntimeError, match="validated options"):
        run.main()


def test_rank_groups_match_the_original_schedule(tmp_path, monkeypatch):
    from experiments.traced_values.carve import solution_groups

    monkeypatch.setattr(stream, "tuning", lambda name: name == "a@0")
    sources, route = tmp_path / "sources", tmp_path / "route"
    tasks = [task(f"{c}@0") for c in "abcdefghi"]
    records = [
        {"id": c, "group": "test", "solution": str(i // 2)}
        for i, c in enumerate("abcdefghi")
    ]
    sources.write_text("".join(json.dumps(r) + "\n" for r in records))
    groups = solution_groups(records)
    order = sorted(set(groups.values()))
    ranks = [{"id": k, "rank": order.index(v)} for k, v in reversed(groups.items())]
    route.write_text("".join(json.dumps(r) + "\n" for r in ranks))
    for size in (None, 8):
        opts = {"seed": 2, "vocabulary_size": size}
        assert stream.batches(tasks, route, ranked=True, **opts) == stream.batches(
            tasks, sources, **opts
        )
    for invalid in (sources.read_text(), "", route.read_text() * 2):
        route.write_text(invalid)
        with pytest.raises(ValueError):
            stream.batches(tasks, route, ranked=True, seed=0)


def test_ungraded_prefix(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(stream, "tuning", lambda name: False)
    payload, route = tmp_path / "shown.gz", tmp_path / "route"
    out, model = tmp_path / "run.json", tmp_path / "model.npz"
    with gzip.open(payload, "wt") as f:
        for key in ("a@0", "b@0", "c@0"):
            item = {
                "behaviour": key,
                "split": "train",
                "inputs": ["2", "3"],
                "outputs": ["2", "3"],
            }
            print(json.dumps(item), file=f)
    route.write_text('{"id":"a","rank":4}\n{"id":"b","rank":4}\n{"id":"c","rank":8}\n')

    def solve(*args, **kw):
        return {"program": [], "actions": ["copy-0"], "termination": "found"}

    for name in ("CONFIG", "SOLVER", "POLICY", "RANKER", "EFFECT"):
        monkeypatch.setattr(run, name, None)
    monkeypatch.setattr(run, "load", lambda *_: pytest.fail("loaded full tasks"))
    monkeypatch.setattr(run, "grade", lambda *a, **kw: pytest.fail("graded"))
    monkeypatch.setattr(run, "provenance", lambda _: {})
    monkeypatch.setattr(
        run, "Solver", lambda words, **kw: SimpleNamespace(words=words, solve=solve)
    )
    monkeypatch.setattr(
        run,
        "ProcessPoolExecutor",
        lambda *a, **kw: nullcontext(SimpleNamespace(map=map)),
    )
    flags = (
        "--slice mine --attempts 10 --feedback ungraded --stream-batches 1 "
        "--stream-ridge --stream-final"
    )
    argv = ["run", str(payload), str(out), "--stream", str(route), *flags.split()]
    monkeypatch.setattr(run.sys, "argv", [*argv, "--save-stream", str(model)])
    run.main()
    assert "ungraded" in capsys.readouterr().out
    rows = list(map(json.loads, run.companions(out)["rows"].read_text().splitlines()))
    assert [r["behaviour"] for r in rows] == ["a@0", "b@0"]  # empty stage zero skipped
    assert all(
        r["submitted"] and not r["graded"] and r["shown"] is r["solved"] is None
        for r in rows
    )
    meta = json.loads(out.read_text())
    assert not meta["updates"] and not meta["summary"]["not_run"]
    assert meta["summary"]["solved"] is None
    assert meta["summary"]["submissions"] == len(rows)
    with np.load(model) as saved:
        info = json.loads(str(saved["metadata"]))
        assert info["training_sha256"] == meta["final_update"]["training_sha256"]
    missing = {"program": None, "actions": None, "termination": "budget"}
    monkeypatch.setattr(run.SOLVER, "solve", lambda *a, **kw: missing)
    row = run.solve_one(stream.load_shown(payload)[0])
    assert row["solved"] is row["shown"] is None and not row["submitted"]
    assert not run.practice_summary([row])["not_run"]
    assert run.practice_summary([row | {"termination": "timeout"}])["not_run"]


def test_shown_projection_ignores_labels(tmp_path):
    payload = tmp_path / "requests.jsonl"
    payload.write_text(
        json.dumps(
            {
                "behaviour": "abc@0",
                "split": "train",
                "inputs": ["0"],
                "outputs": ["1"],
                "program": ["unavailable"],
                "held_out_outputs": ["secret"],
            }
        )
    )
    (request,) = stream.load_shown(payload)
    assert request == stream.Shown("abc@0", "train", ("0",), ("1",))
    assert not hasattr(request, "held_out_outputs") and not hasattr(request, "program")


@pytest.mark.parametrize("limit", ["0", "2"])
def test_prefix_requires_a_positive_limit_and_final_export(monkeypatch, limit):
    flags = "--slice mine --attempts 20 --stream route --stream-batches"
    args = ["run", "payload", "out", *flags.split(), limit]
    if limit == "0":
        args += ["--stream-final", "--save-stream", "model", "--stream-ridge"]
    monkeypatch.setattr(run.sys, "argv", args)
    with pytest.raises(SystemExit):
        run.main()
