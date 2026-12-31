import json
from collections import Counter
from types import SimpleNamespace

import pytest

from experiments.traced_fragments import audit, policy, run, verification
from experiments.traced_fragments.words import vocabulary


def mining_names(n):
    return [str(i) for i in range(100) if not run.tuning(str(i))][:n]


def task():
    return SimpleNamespace(
        behaviour=mining_names(1)[0],
        split="train",
        tags=("mbpp", "traced", "hand-written", "steps-1"),
        inputs=("2",),
        outputs=("4",),
        held_out_inputs=("3", "4"),
        held_out_outputs=("9", "16"),
    )


def naive_fit(program):
    return {
        "program": program,
        "termination": "found",
        "actions": program,
        "attempts": 4,
        "executions": 5,
        "retained": 2,
        "join_attempts": 0,
    }


@pytest.fixture
def teacher(monkeypatch):
    config = SimpleNamespace(
        counterexamples=True,
        slice="mine",
        solve_ms=None,
        indexed=False,
        attempts=11,
        joins=0.1,
    )
    monkeypatch.setattr(run, "CONFIG", config)
    data = task()
    calls = []
    prices = [6]

    def price(inputs, outputs):
        calls.append((inputs, outputs))
        return prices

    monkeypatch.setattr(run, "POLICY", price)
    return data, calls, prices


def test_teacher_restarts_at_remaining_work_and_grades_original_task(
    monkeypatch, teacher
):
    data, calls, prices = teacher
    searches = []

    def solve(inputs, outputs, *, attempts, seconds, costs, joins):
        searches.append((inputs, outputs, attempts))
        assert costs is prices
        assert joins == 0.1
        assert 0 < seconds <= 120
        return naive_fit(("dup", "mul" if len(inputs) > 1 else "add"))

    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=solve))
    row = run.solve_one(data)
    assert calls == [(("2",), ("4",))]
    assert searches == [(("2",), ("4",), 11), (("2", "3"), ("4", "9"), 7)]
    assert row["extra_pairs"] == [0]
    assert row["attempts"] == 8
    assert row["executions"] == 10
    assert row["program"] == ("dup", "mul")
    assert row["solved"] is True


def test_teacher_rejects_a_fit_when_challenge_times_out(monkeypatch, teacher):
    data, _, _ = teacher

    def timeout(*args):
        raise TimeoutError

    monkeypatch.setattr(
        run,
        "SOLVER",
        SimpleNamespace(solve=lambda *args, **kw: naive_fit(("dup", "add"))),
    )
    monkeypatch.setattr(run, "_matches", timeout)
    row = run.solve_one(data)
    assert row["termination"] == "counterexample_timeout"
    assert row["program"] is None
    assert row["solved"] is None
    assert row["attempts"] == 4


def test_teacher_never_reads_held_out_pairs_on_dev():
    data = SimpleNamespace(split="dev", behaviour=mining_names(1)[0])
    with pytest.raises(ValueError, match="mining task"):
        run.solve_with_counterexamples(
            None, data, attempts=10, seconds=1, costs=None, joins=0
        )


def test_extension_filters_unavailable_words_and_matches_word_mass(tmp_path):
    a, b, c = mining_names(3)
    old, fresh, dev = (
        SimpleNamespace(behaviour=a, split="train"),
        SimpleNamespace(behaviour=b, split="train"),
        SimpleNamespace(behaviour=c, split="dev"),
    )
    rows = tmp_path / "extra.jsonl"
    rows.write_text(
        "".join(
            json.dumps({"behaviour": name, "actions": actions, "solved": True}) + "\n"
            for name, actions in (
                (a, ["copy-0", "inc"]),
                (b, ["copy-0", "outside-vocabulary"]),
                (b, ["copy-0", "sq", "sq"]),
                (c, ["copy-0", "inc"]),
            )
        )
    )
    original = [(old, Counter({"inc": 2}))]
    fitted, added, weight = policy.extend_rows(
        original, [old, fresh, dev], [rows], vocabulary(lift=True)
    )
    assert fitted == [(old, Counter({"inc": 1.0})), (fresh, Counter({"sq": 1.0}))]
    assert added == 1
    assert weight == 0.5


def test_teacher_stops_at_the_training_cap(monkeypatch, teacher):
    data, _, _ = teacher
    calls = []

    def solve(x, y, *, attempts, **kwargs):
        calls.append(attempts)
        return naive_fit(("dup", "add")) | {"attempts": attempts}

    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=solve))
    row = run.solve_one(data)
    assert calls == [run.CONFIG.attempts]
    assert row["attempts"] == run.CONFIG.attempts
    assert row["extra_pairs"] == []
    assert row["shown"] and not row["solved"]


@pytest.mark.parametrize("split", ["tune", "all", "world-dev"])
def test_counterexamples_only_available_when_mining(monkeypatch, split, capsys):
    monkeypatch.setattr(
        run.sys,
        "argv",
        [
            "run",
            "input",
            "output",
            "--slice",
            split,
            "--attempts",
            "20",
            "--counterexamples",
        ],
    )
    with pytest.raises(SystemExit):
        run.main()
    assert "--slice mine" in capsys.readouterr().err


def test_verified_stream_separates_first_submission_from_teaching_label(
    monkeypatch, teacher
):
    data, calls, prices = teacher
    run.CONFIG.stream = True
    run.CONFIG.feedback = "verified"
    budgets = []
    original = ("dup", "add")
    corrected = ("dup", "mul")

    def submit(inputs, outputs, *, attempts, costs, **kwargs):
        budgets.append(attempts)
        assert costs is prices
        return naive_fit(original if len(inputs) == 1 else corrected)

    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=submit))
    monkeypatch.setattr(run, "_matches", lambda program, x, y: program == corrected)
    monkeypatch.setattr(
        run,
        "grade",
        lambda program, task, **kw: SimpleNamespace(
            shown=True, solved=program == corrected
        ),
    )
    row = run.solve_one(data)
    assert calls == [(data.inputs, data.outputs)] and budgets == [11, 7]
    assert row["search_calls"] == 2
    assert row["role"] == "training_result"
    assert row["attempts"] == 8 and row["executions"] == 10
    assert row["program"] == corrected and row["actions"] == corrected
    assert row["solved"] is True and row["first"]["solved"] is False
    assert row["first"]["attempts"] == 4 and row["first"]["executions"] == 5
    assert row["first"]["actions"] == original and row["first"]["shown"] is True
    assert audit._cell_row(row, first=True)["program"] == original
    assert audit._cell_row(row, first=False)["program"] == corrected
    assert (
        row["mining_seconds"] >= row["search_seconds"] >= row["first"]["solve_seconds"]
    )


def test_verified_stream_reuses_grade_on_cap_and_keeps_abstention(monkeypatch, teacher):
    data, _, _ = teacher
    run.CONFIG.stream = True
    run.CONFIG.feedback = "verified"
    grades = []

    def score(program, task, **kw):
        grades.append(program)
        return SimpleNamespace(shown=True, solved=False)

    def submit(*args, attempts, **kwargs):
        return naive_fit(("dup", "add")) | {"attempts": attempts}

    monkeypatch.setattr(run, "grade", score)
    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=submit))
    row = run.solve_one(data)
    assert grades == [("dup", "add")]
    assert row["first"]["solved"] is row["solved"] is False
    assert row["first"]["attempts"] == row["attempts"] == run.CONFIG.attempts
    assert row["search_calls"] == 1
    run.SOLVER.solve = lambda *a, **k: naive_fit(None) | {"termination": "budget"}
    row = run.solve_one(data)
    assert row["first"]["program"] is None and row["first"]["solved"] is False
    assert grades == [("dup", "add")]


def test_verified_stream_teaches_only_after_full_success(monkeypatch):
    from contextlib import nullcontext

    from experiments.traced_fragments import stream

    data = task()
    prefix = ("copy-0", "inc")
    corrected = ("copy-0", "sq")
    rows = [
        {
            "first": {"actions": prefix, "solved": False},
            "solved": True,
            "actions": corrected,
        },
        {
            "first": {"actions": prefix, "solved": False},
            "solved": False,
            "actions": prefix,
        },
    ]
    args = SimpleNamespace(
        stream=True,
        feedback="verified",
        stream_ridge=True,
        stream_doubling=True,
        stream_final=False,
        lazy=True,
        stream_library=0,
        save_stream=None,
        strength=1,
        condition=1,
    )
    monkeypatch.setattr(run, "CONFIG", args)
    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(words=vocabulary()))
    monkeypatch.setattr(run, "ProcessPoolExecutor", lambda *a, **kw: nullcontext(None))
    monkeypatch.setattr(run, "_batch_results", lambda pool, tasks: rows)
    seen = []
    monkeypatch.setattr(
        stream.Moments, "observe", lambda self, t, path: seen.append((t, path))
    )
    events = run.solve_batches([(0, [data, data])], {})
    assert next(events)["first"]["solved"] is False and not seen
    list(events)
    assert seen == [(data, corrected)]


@pytest.mark.parametrize("split", ["tune", "all", "world-dev"])
def test_selective_verification_is_training_only(monkeypatch, split, capsys):
    monkeypatch.setattr(
        run.sys,
        "argv",
        [
            "run",
            "input",
            "output",
            "--slice",
            split,
            "--attempts",
            "20",
            "--selective-verification",
        ],
    )
    with pytest.raises(SystemExit):
        run.main()
    assert "--slice mine" in capsys.readouterr().err


def test_practice_labels_respect_shown_pairs_and_keep_training_private():
    data = task()
    for body in [("dup", "add"), ("dup", "mul"), ("drop",), (), ("invalid",)]:
        graded = run.grade(body, data, empty_is_identity=True)
        assert verification.label(body, data) == (graded.shown, graded.solved)
    data.inputs = data.outputs = ("( 1 2 )",)
    data.held_out_inputs = data.held_out_outputs = ("3",)
    assert verification.label((), data) == (True, True)
    data.outputs = ("1 2",)
    assert verification.label((), data) == (False, False)

    for split, name in [
        ("dev", data.behaviour),
        ("train", next(str(i) for i in range(100) if run.tuning(str(i)))),
    ]:
        with pytest.raises(ValueError, match="outside tune"):
            verification.label((), SimpleNamespace(split=split, behaviour=name))


def test_only_unresolved_required_pairs_need_slow_checks(monkeypatch):
    from wandering_light.stack_machine import Int

    outputs = [Int(4), None, Int(16)]
    seen = []
    monkeypatch.setattr(verification, "checker", lambda: lambda p, xs: outputs)

    def slow(program, x, y):
        seen.append((x, y))
        return run._matches(program, x, y)

    monkeypatch.setattr(verification, "_matches", slow)
    data = task()
    body = ("dup", "mul")
    assert verification.label(body, data) == (True, True)
    assert seen == [("3", "9")]
    seen.clear()
    # A completed mismatch already rejects this answer.
    outputs[2] = Int(15)
    assert verification.label(body, data) == (True, False)
    assert not seen
    # Still resolve the shown label even if a withheld example failed.
    outputs[0] = None
    assert verification.label(body, data) == (True, False)
    assert seen == [("2", "4")]


def test_practice_only_changes_the_source_of_training_feedback(monkeypatch, teacher):
    data, _, _ = teacher
    run.CONFIG.selective_verification = True
    run.CONFIG.attempts = 4
    monkeypatch.setattr(
        run,
        "SOLVER",
        SimpleNamespace(solve=lambda *args, **kw: naive_fit(("dup", "add"))),
    )
    monkeypatch.setattr(run, "grade", lambda *a, **kw: pytest.fail("ordinary grade"))
    row = run.solve_one(data)
    assert row["shown"] and not row["solved"]
    assert row["program"] == ("dup", "add")


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        ("--slice mine --verify-early", "--early-joins"),
        ("--slice tune --early-joins --verify-early", "--selective-verification"),
        ("--slice mine --early-joins --verify-early", "--selective-verification"),
        ("--slice tune --early-joins --predict-early", "--model"),
        ("--slice tune --early-joins --early-completion", "--indexed and --affine"),
        ("--slice tune --indexed --affine --early-completion", "require --early-joins"),
        (
            "--slice mine --model not-read.npz --early-joins --predict-early",
            "outside practice",
        ),
        (
            "--slice mine --selective-verification --early-joins --verify-early --indexed",
            "single search",
        ),
    ],
)
def test_early_decision_flags_keep_practice_separate(
    monkeypatch, flags, message, capsys
):
    args = ["run", "input", "output", "--attempts", "100", "--lazy", "--joins", "0.1"]
    monkeypatch.setattr(run.sys, "argv", args + flags.split())
    with pytest.raises(SystemExit):
        run.main()
    assert message in capsys.readouterr().err.split("error:")[-1]


@pytest.mark.parametrize("predict", [True, False])
def test_indexed_subquestions_skip_only_learned_early_exits(
    monkeypatch, teacher, predict
):
    data, _, _ = teacher
    cfg = run.CONFIG
    cfg.counterexamples = cfg.timed_joins = cfg.trace = False
    cfg.indexed = cfg.early_joins = True
    cfg.predict_early = predict
    cfg.fits = 1
    cfg.slice = "tune"
    monkeypatch.setattr(run, "list_output", lambda outputs: True)

    def direct(*args, accept_early, **kwargs):
        assert callable(accept_early) == predict
        return naive_fit(None) | {"termination": "budget"}

    solver = SimpleNamespace(solve=direct, early_joins=True)
    monkeypatch.setattr(run, "SOLVER", solver)

    def indexed(subsolver, *args, **kwargs):
        assert solver.early_joins
        assert subsolver.early_joins == (not predict)
        return naive_fit(("dup", "mul"))

    monkeypatch.setattr(run, "solve_indexed", indexed)
    row = run.solve_one(data, submit_only=True)
    assert row["submitted"] and row["indexed_attempts"] == 4
    assert solver.early_joins


def test_only_practice_can_verify_and_does_not_grade_acceptance_twice(
    monkeypatch, teacher
):
    data, _, _ = teacher
    cfg = run.CONFIG
    cfg.selective_verification = True
    cfg.verify_early = True
    cfg.counterexamples = False
    cfg.fits = 1
    cfg.timed_joins = cfg.trace = False
    checked = []
    wrong = ("dup", "add")
    right = ("dup", "mul")

    def answer(*args, accept_early, **kwargs):
        assert not accept_early(wrong, wrong)
        return naive_fit(right)

    def validate(program, t):
        checked.append(program)
        return verification.PracticeLabel(True, program == right)

    monkeypatch.setattr(verification, "label", validate)
    monkeypatch.setattr(run, "SOLVER", SimpleNamespace(solve=answer))
    result = run.solve_one(data)
    assert checked == [wrong, right]
    assert not result["checked_exit"]["solved"] and result["solved"]

    def hit(*args, accept_early, **kwargs):
        assert accept_early(right, right)
        return naive_fit(right)

    checked.clear()
    run.SOLVER.solve = hit
    result = run.solve_one(data)
    assert result["solved"] and checked == [right]
    with pytest.raises(ValueError, match="ungraded"):
        run.solve_one(data, submit_only=True)
    data.behaviour = next(str(i) for i in range(1000) if run.tuning(str(i)))
    assert "training requests only" in run.solve_one(data)["termination"]
    data.behaviour = mining_names(1)[0]
    data.split = "dev"
    assert "training requests only" in run.solve_one(data)["termination"]
    assert checked == [right]


def test_learned_decision_needs_only_visible_inputs(tmp_path, monkeypatch):
    from experiments.traced_fragments import stopping

    a, b, c = mining_names(3)
    tasks = [
        SimpleNamespace(behaviour=k, split=split, inputs=("2",), outputs=("4",))
        for k, split in [(a, "train"), (b, "train"), (c, "dev")]
    ]

    def row(key, correct):
        program = ["dup", "mul" if correct else "add"]
        return {
            "behaviour": key,
            "checked_exit": {"program": program, "solved": correct},
        }

    path = tmp_path / "decisions.jsonl"
    rows = [row(a, True), row(b, False), row(c, False)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    model = stopping.fit(tasks, [path], policy.features)
    assert model["stop_offset"] == 0.5
    monkeypatch.setattr(run, "CONFIG", SimpleNamespace(predict_early=True))
    monkeypatch.setattr(run, "POLICY", SimpleNamespace(model=model))
    monkeypatch.setattr(
        verification, "label", lambda *a: pytest.fail("saw deployment labels")
    )
    shown = SimpleNamespace(inputs=("2",), outputs=("4",))
    for r in rows[:2]:
        trial = r["checked_exit"]
        result = {}
        decide = run._early_decision(shown, result)
        assert bool(decide(trial["program"], ())) == trial["solved"]
        assert result["decision"]["commit"] == trial["solved"]
    with pytest.raises(ValueError, match="no early labels"):
        stopping.fit(tasks[-1:], [path], policy.features)


@pytest.mark.parametrize("probe", ["found", "budget", "indexed_safety_timeout"])
def test_early_completion_charges_only_spent_attempts(monkeypatch, teacher, probe):
    data, _, _ = teacher
    data.outputs = ("(2)",)
    cfg = run.CONFIG
    cfg.counterexamples = cfg.timed_joins = cfg.trace = False
    cfg.indexed = cfg.early_joins = cfg.early_completion = cfg.affine = True
    cfg.attempts, cfg.indexed_reserve, cfg.fits = 20000, 10, 1
    cfg.slice = "tune"
    budgets = []

    def direct(*args, attempts, complete_early, **kwargs):
        assert attempts == 18000
        stop = complete_early(run.OutputFit())
        assert stop == (probe != "budget")
        return naive_fit(None) | {
            "termination": "stopped" if stop else "budget",
            "early_join_attempts": 2,
            "early_joined": False,
            "join_attempts": 2,
        }

    def indexed(solver, *args, attempts, **kwargs):
        assert not solver.early_joins and run.SOLVER.early_joins
        budgets.append(attempts)
        if len(budgets) > 1:
            return naive_fit(None) | {"termination": "budget", "attempts": attempts}
        if probe == "found":
            return naive_fit(("nil", "cons")) | {"route": "indexed-map"}
        return naive_fit(None) | {"termination": probe}

    monkeypatch.setattr(
        run, "SOLVER", SimpleNamespace(solve=direct, early_joins=True, words=[])
    )
    monkeypatch.setattr(run, "solve_indexed", indexed)
    row = run.solve_one(data, submit_only=True)
    assert row["early_indexed_attempts"] == 4
    assert row["termination"] == probe
    assert row["submitted"] == (probe == "found")
    assert row["early_join_attempts"] == row["join_attempts"] == 2
    assert row["attempts"] == row["indexed_attempts"] + 4
    assert row["executions"] == 5 * (1 + len(budgets))
    assert budgets == ([1000, 1996] if probe == "budget" else [1000])
    if probe == "found":
        assert row["early_completion"] == "indexed-map"


def test_early_formula_can_submit_without_a_list_reserve(monkeypatch, teacher):
    from experiments.traced_fragments.words import Word

    data, _, _ = teacher
    data.inputs = ("10", "25", "30")
    data.outputs = ("203", "503", "603")
    cfg = run.CONFIG
    cfg.counterexamples = cfg.timed_joins = cfg.trace = False
    cfg.indexed = cfg.early_joins = cfg.early_completion = cfg.affine = True
    cfg.attempts, cfg.fits, cfg.slice = 1000, 1, "tune"
    inc = Word("inc", "i", 1, ("1", "add"), False)
    add = Word("add", "ii", 2, ("add",), True)
    solver = run.Solver([inc, add], lazy=True, early_joins=True)
    monkeypatch.setattr(run, "SOLVER", solver)
    monkeypatch.setattr(run, "POLICY", None)
    row = run.solve_one(data, submit_only=True)
    assert row["submitted"] and row["early_completion"] == row["affine"] == "single"
    assert "indexed_attempts" not in row
    assert row["attempts"] == 180 + row["join_attempts"]
    assert row["solved"] is None
