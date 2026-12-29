import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiments.traced_fragments import policy, run, work
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary


def selected(*names):
    words = {word.name: word for word in vocabulary()}
    return [words[name] for name in names]


def test_work_records_only_immediate_fuel_and_does_not_change_search():
    words = selected("neg")
    args = (("2", "3"), ("7", "8"))
    plain = Solver(words, lazy=True)
    observer = Solver(words, lazy=True, profile=True)
    for i in (1, 2):
        result = observer.solve(*args, attempts=20)
        assert result == plain.solve(*args, attempts=20)
        assert result["attempts"] == 2
        assert result["executions"] == 4
        # neg(neg(x)) costs one screening miss. Completing its column is deferred.
        # Negation expands to 0, swap, sub.
        expected = i * (16 + len(words[0].body))
        assert observer.work[0, 0, 0] == expected
        assert observer.work.sum() == expected


def test_filter_is_per_solver_and_never_prevents_input_reads_or_joins():
    only = selected("inc")
    mask = np.ones((1, 2, 1), dtype=bool)
    a = Solver(only, lazy=True, blocked=mask)
    b = Solver(only, lazy=True)
    mask.fill(False)
    data = (("1", "2"), ("3", "4"))
    assert b.solve(*data, attempts=8)["program"]
    blocked = a.solve(*data, attempts=8)
    assert blocked["program"] is None and blocked["skipped"] == 1
    assert blocked["attempts"] == 1
    assert a.solve(data[0], ("2", "3"), attempts=8)["program"]
    words = selected("inc", "add")
    join = Solver(words, lazy=True, blocked=np.ones((2, 2, 2)))
    result = join.solve(
        ("7 11", "22 43"), ("19", "66"), costs=[3, 30], attempts=8, joins=0.875
    )
    assert result["joined"] and result["program"]
    with pytest.raises(ValueError, match="mask"):
        Solver(words, blocked=np.ones(2))
    with pytest.raises(ValueError, match="lazy"):
        Solver(words, profile=True)


def test_protect_commutative_pairs_ties_and_distinct_argument_slots():
    words = selected("inc", "neg", "sub", "add")
    costs = np.zeros((4, 2, 4))
    costs[3, 1, 0] = 8
    costs[3, 0, 1] = 6
    costs[2, :, 0] = 3
    costs[0, 0, 1] = 2
    good = [("copy-0", "inc", "copy-1", "add"), ("copy-0", "inc", "copy-1", "sub")]
    skip = work.filter_pairs(words, costs, good, 0.5)
    expected = np.zeros_like(skip)
    expected[3, :, 1] = True
    expected[2, 1, 0] = True
    np.testing.assert_array_equal(skip, expected)
    assert not work.filter_pairs(words, costs * 0, good, 0.5).any()
    assert not work.filter_pairs(words, costs, good, 0).any()
    assert work.filter_pairs(words, costs, good, 1)[0, 0, 1]
    assert not work.filter_pairs(words, costs, good, 1)[2, 0, 0]
    aligned = work.align(skip, [w.name for w in words], selected("sub", "sq", "inc"))
    assert aligned[0, 1, 2] and aligned.sum() == 1


def test_profile_and_fit_cover_training_only_and_ignore_grades_in_submitted_mode(
    tmp_path, monkeypatch
):
    data = [SimpleNamespace(behaviour=n, split="train") for n in ("a", "b", "tune")]
    payload = tmp_path / "tasks"
    payload.touch()
    raw = tmp_path / "logs"
    extra = tmp_path / "more"
    profile = tmp_path / "work.npz"
    output = tmp_path / "policy.npz"
    monkeypatch.setattr(policy, "load", lambda _: data)
    monkeypatch.setattr(policy, "tuning", lambda n: n == "tune")
    monkeypatch.setattr(
        policy, "fit", lambda rows, words, reg: {"prior": np.zeros(len(words))}
    )

    def row(name, a, b):
        return (
            json.dumps(
                {
                    "behaviour": name,
                    "program": [a, b],
                    "actions": ["copy-0", a, b],
                    "solved": False,
                }
            )
            + "\n"
        )

    raw.write_text(row("a", "inc", "neg") + row("tune", "neg", "neg"))
    extra.write_text(row("b", "neg", "inc"))
    np.savez(
        profile,
        work=np.ones((2, 2, 2)),
        metadata=json.dumps({"word_names": ["inc", "neg"]}),
    )
    monkeypatch.setattr(
        policy.sys,
        "argv",
        [
            "policy",
            str(payload),
            str(output),
            str(raw),
            "--feedback",
            "submitted",
            "--extend",
            str(extra),
            "--work-profile",
            str(profile),
            "--skip-fraction",
            "1",
        ],
    )
    policy.main()
    with np.load(output) as z:
        meta = json.loads(str(z["metadata"]))
        assert meta["work_sha256"] == run.sha256(profile)
        inc, neg = (meta["word_names"].index(x) for x in ("inc", "neg"))
        assert not z["blocked"][neg, 0, inc] and not z["blocked"][inc, 0, neg]
        assert z["blocked"][neg, 0, neg] and z["blocked"][inc, 0, inc]
        assert "failure" not in z


def test_profile_does_not_confuse_independent_names(tmp_path):
    x, y = selected("inc", "neg")
    original = x._replace(name="learn-0")
    other = y._replace(name="learn-0")
    profile = tmp_path / "profile.npz"
    meta = {
        "word_names": [x.name, original.name],
        "library": [x, original],
        "payload_sha256": "a",
    }
    np.savez(profile, work=np.ones((2, 2, 2)), metadata=json.dumps(meta))
    with pytest.warns(UserWarning, match="source groups"):
        table = work.read(profile, [other, x._replace(cost=1)], train_sha256="b")
    assert table[1, 0, 1] == 1 and table[0].sum() == 0 and table[:, :, 0].sum() == 0
    assert work.read(profile, [original, x]).all()


@pytest.mark.parametrize("prefix", [None, 0, 1, 2, 5])
def test_library_prefix_limits_calls_without_repricing(tmp_path, monkeypatch, prefix):
    base = vocabulary()
    learned = [
        word._replace(name=f"learn-{i}")
        for i, word in enumerate(selected("inc", "neg"))
    ]
    meta = {
        "word_names": [w.name for w in base + learned],
        "extra": [{"word": w} for w in learned],
    }
    path = tmp_path / "prices.npz"
    # The last word carries most of the probability, even when unavailable.
    prior = np.zeros(len(base) + len(learned))
    prior[-1] = 9
    model = {"metadata": json.dumps(meta), "prior": prior}
    np.savez(path, **model)
    args = ["run", "data", "out", "--slice", "tune", "--attempts", "100"]
    args.extend(["--model", str(path), "--condition", "0"])
    if prefix is not None:
        args.extend(["--library-prefix", str(prefix)])
    monkeypatch.setattr(run.sys, "argv", args)

    class InspectedError(Exception):
        pass

    def inspect(words, loaded, **kwargs):
        assert words == base + learned[:prefix]
        full = policy.Policy(base + learned, model, **kwargs)
        limited = policy.Policy(words, loaded, **kwargs)
        assert limited((), ()) == full((), ())[: len(words)]
        raise InspectedError

    monkeypatch.setattr(run, "Policy", inspect)
    with pytest.raises(InspectedError):
        run.main()


@pytest.mark.parametrize("flags", [["0"], ["-1", "--model", "prices.npz"]])
def test_library_prefix_requires_model_and_nonnegative_limit(
    monkeypatch, capsys, flags
):
    args = ["run", "data", "out", "--slice", "tune", "--attempts", "100"]
    monkeypatch.setattr(run.sys, "argv", [*args, "--library-prefix", *flags])
    with pytest.raises(SystemExit):
        run.main()
    assert "--library-prefix requires" in capsys.readouterr().err


def test_profile_collects_only_real_training_inputs(tmp_path, monkeypatch):
    payload = tmp_path / "payload"
    payload.touch()
    args = [
        "run",
        str(payload),
        str(tmp_path / "out.json"),
        "--slice",
        "mine",
        "--attempts",
        "5",
        "--lazy",
        "--record-work",
        str(tmp_path / "work.npz"),
    ]
    tasks = [
        SimpleNamespace(behaviour=name, split=split)
        for name, split in (("fit", "train"), ("tune", "train"), ("other", "dev"))
    ]
    monkeypatch.setattr(run.sys, "argv", args)
    monkeypatch.setattr(run, "load", lambda p: tasks)
    monkeypatch.setattr(run, "tuning", lambda x: x == "tune")

    class RecordedError(Exception):
        pass

    def inspect(batches, _):
        assert batches == [(0, [tasks[0]])]
        raise RecordedError

    monkeypatch.setattr(run, "solve_batches", inspect)
    with pytest.raises(RecordedError):
        run.main()


def test_profile_chunks_preserve_task_order_and_sum_over_batches(monkeypatch):
    words = selected("neg")
    solver = Solver(words, lazy=True, profile=True)
    monkeypatch.setattr(run, "SOLVER", solver)

    class ForkPool:
        def map(self, fn, parts):
            for part in parts:
                with monkeypatch.context() as fork:
                    fork.setattr(
                        run, "SOLVER", SimpleNamespace(work=solver.work.copy())
                    )
                    rows, mass = fn(part)
                yield rows, mass

    def solve_local(i):
        run.SOLVER.work[0, 0, 0] += i
        return i

    monkeypatch.setattr(run, "solve_one", solve_local)
    for end in (21, 3, 0):
        problems = list(range(end))
        before = solver.work.sum()
        assert run._batch_results(ForkPool(), problems) == problems
        assert solver.work.sum() == before + sum(problems)
