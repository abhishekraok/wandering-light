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
        config = json.loads(str(model["metadata"]))["config"]
        assert config["feedback"] == "submitted"
        assert config["optimizer"] == "lbfgs"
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


def test_request_order_matches_external_first_seen_ranks(tmp_path, monkeypatch):
    # Nonadjacent variants, nested IDs and identical examples across different IDs.
    names = ["z@q@a", "y@0", "b@0", "c@0", "z@q@b", "a@0", "y@t", "d@0", "x@0", "f@0"]
    items = [task(name) for name in names]
    monkeypatch.setattr(stream, "tuning", lambda name: name == "y@t")
    ranks = {}
    for t in items:
        ranks.setdefault(t.behaviour.rsplit("@", 1)[0], len(ranks))
    route = tmp_path / "rank"
    with route.open("w") as f:
        for key, rank in reversed(ranks.items()):
            print(json.dumps({"id": key, "rank": rank}), file=f)
    for size in (None, 8):
        opts = {"seed": 42, "vocabulary_size": size, "ranked": True}
        grouped = stream.batches(items, None, **opts)
        assert grouped == stream.batches(items, route, **opts)
        stages = {t.behaviour: s for s, group in grouped for t in group}
        assert stages["z@q@a"] == stages["z@q@b"]
        assert set(stages) == {
            t.behaviour for t in items if not t.behaviour.startswith("y@")
        }


@pytest.mark.parametrize(
    "extra",
    [
        "",
        "--feedback submitted",
        "--feedback verified",
        "--feedback fixed",
        "--stream route --feedback ungraded",
    ],
)
def test_id_schedule_is_only_for_ungraded_practice(extra, monkeypatch, capsys):
    argv = "run payload output --slice mine --attempts 10 --stream-by-id"
    monkeypatch.setattr(run.sys, "argv", argv.split() + extra.split())
    with pytest.raises(SystemExit):
        run.main()
    assert "--stream-by-id" in capsys.readouterr().err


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


@pytest.mark.parametrize("grow", [None, (1, 1)])
def test_ridge_state_round_trip(tmp_path, grow):
    words = vocabulary(lift=True)
    learner = stream.Moments(words, grow=grow)
    query = task("private-example")
    path = ["copy-0", "neg", "sq"]
    if grow:
        learner.observe(query, ["copy-0", "sq", "neg"])
    for _ in range(6):
        learner.observe(query, path)
    model, update = learner.estimate()
    state = tmp_path / "state.npz"
    learner.save_state(state, {"stream_groups": 3, "final_update": update})
    with pytest.raises(FileExistsError):
        learner.save_state(state, {"stream_groups": 3, "final_update": update})
    with np.load(state, allow_pickle=False) as archive:
        assert set(archive.files) == {"frequency", "gram", "cross", "metadata"} | (
            {"sums"} if grow else set()
        )
        assert query.behaviour not in str(archive["metadata"])
    with pytest.raises(ValueError, match="incompatible"):
        stream.Moments(words, grow=grow, relational=True).restore(state)

    restored = stream.Moments(words, grow=grow)
    assert restored.restore(state) == (3, update["training_sha256"])
    current, info = restored.estimate()
    assert update["extra"] == info["extra"]
    for key, array in model.items():
        np.testing.assert_array_equal(array, current[key])
    if grow:
        assert info["extra"][0]["word"].name == "learn-0"
        assert learner.library.table.sweeps == restored.library.table.sweeps > 0
    # A served temporary id must expand under the recovered definitions.
    for i in range(8):
        q = task(f"fresh-{i}")
        actions = ["copy-0", "learn-0"] if grow and i == 0 else ["copy-0", "sq", "neg"]
        for trial in (learner, restored):
            trial.observe(q, actions)
        if i in (1, 3, 7):
            expected, ref = learner.estimate()
            actual, info = restored.estimate()
            assert info["extra"] == ref["extra"]
            for k, v in expected.items():
                np.testing.assert_array_equal(v, actual[k])


def test_practice_then_resume_on_new_groups(tmp_path, monkeypatch):
    import hashlib

    words = [w for w in vocabulary() if w.name in {"sq", "neg"}]
    monkeypatch.setattr(run, "vocabulary", lambda **kw: words)
    monkeypatch.setattr(stream, "tuning", lambda *_: False)
    monkeypatch.setattr(run, "provenance", lambda _: {})
    monkeypatch.setattr(run, "grade", lambda *_: pytest.fail("graded practice"))
    monkeypatch.setattr(run, "load", lambda *_: pytest.fail("read grades"))
    for field in ("CONFIG", "SOLVER", "POLICY", "RANKER", "EFFECT"):
        monkeypatch.setattr(run, field, None)
    monkeypatch.setattr(run, "Solver", lambda words, **kw: SimpleNamespace(words=words))
    monkeypatch.setattr(run, "ProcessPoolExecutor", lambda *a, **kw: nullcontext(None))
    path = ["copy-0", "neg", "sq"]

    def submit(_, batch):
        for request in batch:
            yield {
                "behaviour": request.behaviour,
                "program": ["neg", "sq"],
                "actions": path,
                "termination": "found",
                "graded": False,
                "solved": None,
                "shown": None,
                "submitted": True,
            }

    monkeypatch.setattr(run, "_batch_results", submit)

    def serve(tag, groups, *opts, by_id=False):
        payload, route = tmp_path / tag, tmp_path / (tag + "-rank")
        out = tmp_path / (tag + ".json")
        with payload.open("w") as requests, route.open("w") as ranks:
            for i in range(groups):
                key = f"{tag}-{i}"
                print(json.dumps({"id": key, "rank": i}), file=ranks)
                for suffix in ("a", "b"):
                    item = task(key + "@" + suffix)
                    print(json.dumps(vars(item)), file=requests)
        state = tmp_path / (tag + "-state.npz")
        flags = "--slice mine --attempts 10 --feedback ungraded --stream-ridge --stream-doubling --stream-relations --stream-grow 1 48 --stream-final"
        argv = [
            "run",
            str(payload),
            str(out),
            *(["--stream-by-id"] if by_id else ["--stream", str(route)]),
            *flags.split(),
            "--save-stream-state",
            str(state),
            *map(str, opts),
        ]
        monkeypatch.setattr(run.sys, "argv", argv)
        run.main()
        rows = list(
            map(json.loads, run.companions(out)["rows"].read_text().splitlines())
        )
        result = json.loads(out.read_text())
        assert result["stream_state_sha256"] == run.sha256(state)
        return state, result, rows

    # Two variants of each group. A checkpoint prefix keeps the first two groups.
    state, before, rows = serve("practice", 6, "--stream-batches", 2)
    assert before["stream_groups"] == 2 and [r["stream_stage"] for r in rows] == [
        0,
        0,
        1,
        1,
    ]
    weights = tmp_path / "weights.npz"
    next_state, after, rows = serve(
        "next", 7, "--resume-stream", state, "--save-stream", weights, by_id=True
    )
    assert [r["stream_stage"] for r in rows] == [2] * 4 + [4] * 8 + [8] * 2
    assert after["config"]["stream_by_id"] and after["config"]["stream"] is None
    assert "stream_sha256" not in after and after["payload_sha256"] == run.sha256(
        tmp_path / "next"
    )
    assert "stream_by_id" not in before["config"]
    with np.load(next_state) as checkpoint:
        assert (
            json.loads(str(checkpoint["metadata"]))["stream_order"]
            == after["stream_order"]
        )
    assert after["resume_stream_sha256"] == run.sha256(state)
    assert after["stream_groups"] == 9 and after["resume_groups"] == 2
    assert after["updates"][0]["extra"] == before["final_update"]["extra"]
    assert [u["stage"] for u in after["updates"]] == [2, 4, 8]
    chain = [before["final_update"]["training_sha256"]]
    records = iter([*after["updates"], after["final_update"]])
    for i, row in enumerate(rows):
        if i in (0, 4, 12):
            expected = hashlib.sha256(json.dumps(chain).encode()).hexdigest()
            assert next(records)["training_sha256"] == expected
        chain.append([row["behaviour"], path])
    expected = hashlib.sha256(json.dumps(chain).encode()).hexdigest()
    assert after["final_update"]["training_sha256"] == expected
    assert after["stream_model_sha256"] == run.sha256(weights)
    trial = stream.Moments(words, relational=True, grow=(1, 48))
    assert trial.restore(next_state) == (9, expected)
    with np.load(weights) as saved:
        for k, v in trial.estimate()[0].items():
            np.testing.assert_array_equal(v, saved[k])
    # The previous segment stopped partway through its next refresh interval.
    _, tail, rows = serve("tail", 1, "--resume-stream", next_state)
    assert [r["stream_stage"] for r in rows] == [9, 9]
    assert tail["stream_groups"] == 10 and tail["resume_training_sha256"] == expected


@pytest.mark.parametrize(
    ("args", "flag"),
    [
        ("--save-stream-state state", "--stream-doubling"),
        ("--resume-stream state --stream-ridge", "--stream-doubling"),
        (
            "--stream-doubling --stream-ridge --save-stream-state state",
            "--stream-final",
        ),
        (
            "--stream-doubling --stream-ridge --stream-final --save-stream state --save-stream-state state",
            "separate",
        ),
    ],
)
def test_state_flag_requirements(monkeypatch, capsys, args, flag):
    opts = "run requests summary --attempts 10 --slice mine --stream route"
    monkeypatch.setattr(run.sys, "argv", opts.split() + args.split())
    with pytest.raises(SystemExit):
        run.main()
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        "--review-answers all",
        "--recompute-retries",
        "--retry-attempts 0",
        "--retry-attempts 5 --feedback verified",
        "--retry-attempts 5 --record-work work",
    ],
)
def test_reject_incompatible_retries(monkeypatch, capsys, flags):
    command = "run in out --slice mine --attempts 1 --stream route --feedback ungraded --stream-ridge"
    monkeypatch.setattr(run.sys, "argv", command.split() + flags.split())
    with pytest.raises(SystemExit):
        run.main()
    assert "--retry-attempts" in capsys.readouterr().err


@pytest.mark.parametrize("recompute", [False, True])
def test_retry_command_exports_only_the_first_pass(tmp_path, monkeypatch, recompute):
    from experiments.traced_fragments import deferred

    for name in ("CONFIG", "SOLVER", "POLICY", "RANKER", "EFFECT"):
        monkeypatch.setattr(run, name, None)
    monkeypatch.setattr(run, "load", lambda *_: pytest.fail("loaded grades"))
    monkeypatch.setattr(run, "grade", lambda *a, **kw: pytest.fail("graded"))
    monkeypatch.setattr(run, "provenance", lambda _: {})
    monkeypatch.setattr(stream, "tuning", lambda _: False)
    words = [w for w in vocabulary() if w.name in {"neg", "sq"}]
    monkeypatch.setattr(run, "vocabulary", lambda **kw: words)
    payload = tmp_path / "shown"
    payload.write_text(
        "".join(
            json.dumps(vars(task(name, targets))) + "\n"
            for name, targets in (("a@0", ("2", "3")), ("a@1", ("4", "9")))
        )
    )
    flags = "--slice mine --attempts 1 --lazy --stream-by-id --feedback ungraded --stream-ridge --stream-doubling"

    def invoke(name, *extra):
        out = tmp_path / (name + ".json")
        args = ["run", str(payload), str(out), *flags.split(), *extra]
        monkeypatch.setattr(run.sys, "argv", args)
        run.main()
        rows = run.companions(out)["rows"].read_text().splitlines()
        return json.loads(out.read_text()), list(map(json.loads, rows))

    original = tmp_path / "stock.npz"
    updated = tmp_path / "retry.npz"
    plain, rows = invoke("plain", "--stream-final", "--save-stream", str(original))
    retry = ("--retry-attempts", "30", "--review-answers", "all")
    if recompute:
        retry += ("--recompute-retries",)
    result, final = invoke("retry", *retry, "--save-stream", str(updated))
    assert [r["submitted"] for r in rows] == [True, False]
    assert [r["behaviour"] for r in final] == [r["behaviour"] for r in rows]
    assert all(r["submitted"] and r["solved"] is None for r in final)
    for row, old in zip(final, rows, strict=True):
        assert row["first_pass"]["actions"] == old["actions"]
    assert (
        result["final_update"]["training_sha256"]
        == plain["final_update"]["training_sha256"]
    )
    with np.load(original) as left, np.load(updated) as right:
        for k in left.files:
            if k != "metadata":
                np.testing.assert_array_equal(left[k], right[k])
    work = result["deferred"]
    assert work["reviewed"] == work["retried"] == 1
    assert (work["pending_bytes"] == 0) == recompute
    assert (
        result["summary"]["total_wall_clock_seconds"]
        == work["total_work"]["search_seconds"]
    )
    assert final[-1]["menu_stage"] == result["stream_groups"] == 1

    def interrupt(*args):
        raise RuntimeError("interrupted")

    monkeypatch.setattr(deferred.DeferredSearch, "finish", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        invoke("interrupted", *retry)
    paths = run.companions(tmp_path / "interrupted.json")
    assert not paths["rows"].exists() and not paths["summary"].exists()
    partial = paths["partial"].read_text().splitlines()
    assert [json.loads(r)["actions"] for r in partial] == [r["actions"] for r in rows]
