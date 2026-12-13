import argparse
import hashlib
import shutil

import pytest

from experiments.learned_words import beam
from experiments.learned_words.prune import keep
from experiments.learned_words.run import (
    cell_record,
    choose_fits,
    companions,
    comparable,
    fresh,
    mine,
    mine_command,
    rows_of,
    sha256,
    solve,
    summarize,
    summarize_fits,
    words,
)
from wandering_light.macro_actions import expand_program
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, Task, run_program
from wandering_light.stack_pbe_eval import grade


@pytest.fixture(scope="module", autouse=True)
def native_engine():
    if shutil.which("c++") is None:
        pytest.skip("native beam requires a C++20 compiler")
    beam.build()


def test_a_custom_word_is_one_action_and_expands_for_the_grader():
    shown = ("(2 3)", "(7 -1)", "(8 5)", "(-3 -9)", "(1 4 3)")
    outputs = ("5", "6", "13", "-12", "8")
    library = beam.Library(
        [*words("none", None), ("total", ["0", "[", "add", "]", "fold"])]
    )
    result = beam.search(shown, outputs, library, seed=0, width=1, seconds=30)
    assert result.actions == ("total",)
    for given, wanted in zip(shown, outputs, strict=True):
        actual, _ = run_program(result.program, parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)
    assert beam.search(shown, shown, library, seed=0, width=1, seconds=30).program == ()


@pytest.mark.parametrize(
    ("word", "inputs", "outputs"),
    [
        ("abs", ("-4", "3", "-7"), ("4", "3", "7")),
        ("gcd", ("12 18", "8 3", "14 7"), ("6", "1", "7")),
        ("seconds", ("((1 2) (3 4))", "((6 7))"), ("(2 4)", "(7)")),
    ],
)
def test_authored_control_words_match_the_grader(word, inputs, outputs):
    library = beam.Library(words("authored", None))
    result = beam.search(inputs, outputs, library, seed=0, width=1, seconds=30)
    assert result.program == tuple(expand_program([word]))


def test_mining_names_the_shared_fragment_and_reuses_it():
    programs = {
        "a@1": ("dup", "mul", "1", "add"),
        "b@1": ("dup", "mul", "swap", "drop"),
        "c@1": ("swap", "dup", "mul", "1", "add"),
        "c@2": ("dup", "mul", "dup", "mul", "1", "add"),  # same family as c@1
    }
    chosen = mine(programs)
    assert chosen[0]["body"] == ["dup", "mul", "1", "add"]
    assert chosen[0]["families"] == 2
    assert all(w["families"] >= 2 for w in chosen)


def test_an_attempts_budget_stops_the_search_the_same_way_every_time():
    library = beam.Library(words("none", None))
    shown = ("(3 1 2)", "(5 4)", "(7 9 8 1)", "(2)")
    outputs = ("6", "20", "504", "2")  # products: out of reach in 500 attempts
    runs = [
        beam.search(shown, outputs, library, seed=0, width=64, seconds=30, attempts=500)
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert runs[0].termination == "budget"
    assert runs[0].attempts == 500


def test_a_zero_or_negative_budget_is_rejected_not_unlimited():
    library = beam.Library(words("none", None))
    for bad in (0, -1):
        with pytest.raises(ValueError, match="attempts"):
            beam.search(
                ("1",), ("2",), library, seed=0, width=1, seconds=5, attempts=bad
            )


def test_ungraded_rows_stay_out_of_the_solve_rate():
    rows = [
        {
            "behaviour": "a@1",
            "band": "2",
            "solved": True,
            "termination": "found",
            "actions": ["dup"],
        },
        {"behaviour": "b@1", "band": "2", "solved": False, "termination": "budget"},
        {
            "behaviour": "c@1",
            "band": "3",
            "solved": None,
            "termination": "grade_timeout",
        },
    ]
    summary = summarize(rows)
    assert (summary["solved"], summary["tasks"], summary["rows"]) == (1, 2, 3)
    assert summary["not_run"] == ["c@1"]
    assert summary["by_band"]["3"]["tasks"] == 0


def test_pruning_keeps_words_with_solves_and_few_wrong_fits():
    library = [{"name": name, "body": ["dup"]} for name in ("w0", "w1", "w2", "w3")]
    searched = {w["name"]: w["body"] for w in library}
    rows = [
        {"program": ["dup"], "solved": True, "actions": ["w0", "w0", "w2"]},
        {"program": ["dup"], "shown": True, "solved": False, "actions": ["w1", "w2"]},
        {"program": ["dup"], "shown": True, "solved": False, "actions": ["w2"]},
        # Rejected on the shown examples by the grader: not a wrong fit.
        {"program": ["dup"], "shown": False, "solved": False, "actions": ["w0"]},
        {"program": ["dup"], "shown": False, "solved": False, "actions": ["w0"]},
        {"program": ["dup"], "solved": None, "actions": ["w3"]},
        {"program": None, "solved": False, "actions": None},
    ]
    # An earlier round's w1 had another body: its solve is no evidence for this w1.
    other = {"program": ["drop"], "solved": True, "actions": ["w1"]}
    evidence = [(r, searched) for r in rows] + [(other, {"w1": ["drop"]})]
    kept, dropped, mismatched = keep(library, evidence)
    assert [w["name"] for w in kept] == ["w0"]
    assert {w["name"]: (w["solves"], w["wrong_fits"]) for w in dropped} == {
        "w1": (0, 1),
        "w2": (1, 2),
        "w3": (0, 0),
    }
    assert mismatched == 1


def test_an_extensionless_rerun_gets_one_new_stem_for_all_its_files(tmp_path):
    out = tmp_path / "cell"
    first = companions(out)
    first["rows"].write_text("first run\n")
    again = fresh(out)
    assert again != out
    files = companions(again)
    assert files["rows"].name == f"{again.name}.rows.jsonl"
    assert files["partial"].name == f"{again.name}.rows.jsonl.partial"
    assert not any(p.exists() for p in files.values())
    assert first["rows"].read_text() == "first run\n"
    assert companions(tmp_path / "cell.json")["rows"].name == "cell.rows.jsonl"


def test_cells_grading_different_tasks_are_not_ranked(tmp_path):
    import json

    def cell(name, marks):
        rows = [{"behaviour": b, "solved": v} for b, v in marks.items()]
        path = tmp_path / f"{name}.json"
        rows_of(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
        graded = [v for v in marks.values() if v is not None]
        summary = {"solved": sum(graded), "tasks": len(graded)}
        path.write_text(json.dumps({"summary": summary}))
        return cell_record(path)

    a = cell("a", {"x": True, "y": False, "c": False})
    b = cell("b", {"x": False, "y": True, "c": False})
    timed_out = cell("t", {"x": True, "y": False, "c": None})
    nothing = cell("n", {"x": None})
    assert (a["rate"], a["rows"], a["rows_sha256"]) == (
        100 / 3,
        str(rows_of(tmp_path / "a.json")),
        sha256(rows_of(tmp_path / "a.json")),
    )
    assert comparable([a, b]) is None
    assert (
        comparable([a, timed_out]) == "inconclusive: cells graded different task sets"
    )
    assert comparable([nothing]) == "inconclusive: no task graded"


def test_an_existing_output_is_left_alone_and_the_new_one_is_suffixed(tmp_path):
    import json

    train = tmp_path / "train.jsonl"
    train.write_text("")
    rows = tmp_path / "found.rows.jsonl"
    rows.write_text("")
    out = tmp_path / "words.json"
    out.write_text('{"old": true}')
    written = mine_command(
        argparse.Namespace(sources=[rows], out=str(out), train=train)
    )
    assert json.loads(out.read_text()) == {"old": True}
    assert written != out
    assert written.name.startswith("words.") and written.suffix == ".json"
    assert json.loads(written.read_text())["sources"] == [[str(rows), sha256(rows)]]


def digest(program):
    if program is None:
        return None
    return hashlib.sha256(" ".join(program).encode()).hexdigest()[:16]


# Recorded with the engine at 766d45a, before it could collect several fits.
# fits=1 must keep stopping at the first fit: these must never move.
FIRST_FIT_PINS = [
    ("none", ("(2 3)", "(7 -1)", "(8 5)", "(-3 -9)", "(1 4 3)", "nil"),
     ("5", "6", "13", "-12", "8", "0"), 64, 20000, (None, "budget", 20000, 13)),
    ("none", ("2", "3", "-1", "5", "0", "4"), ("5", "10", "2", "26", "1", "17"),
     16, 20000, ("2f2848e9709922e7", "found", 993, 4)),
    ("none", ("3 4", "1 9", "-2 5", "0 0"), ("-1", "-8", "-7", "0"), 32, 20000,
     ("ddc6e2b224d0fd82", "found", 14, 1)),
    ("none", ("(3 1 2)", "(5 4)", "(7 9 8 1)", "(2)"), ("6", "20", "504", "2"),
     64, 3000, (None, "budget", 3000, 4)),
    ("authored", ("-4", "3", "-7", "0"), ("8", "6", "14", "0"), 64, 20000,
     (None, "budget", 20000, 4)),
    ("authored", ("(3 1 2)", "(5 4)", "(7 9 8 1)", "(2)"),
     ("(1 2 3)", "(4 5)", "(1 7 8 9)", "(2)"), 256, 50000,
     ("9058af9e8e6ba0c0", "found", 115, 1)),
    ("authored", ("(1 2 3)", "(4 5)", "(7)", "nil"), ("3", "2", "1", "0"), 1024,
     50000, ("ae44aaf7e75a51e7", "found", 89, 1)),
]  # fmt: skip


@pytest.mark.parametrize(
    ("spec", "shown", "outputs", "width", "attempts", "pinned"), FIRST_FIT_PINS
)
def test_one_fit_searches_exactly_as_before(
    spec, shown, outputs, width, attempts, pinned
):
    library = beam.Library(words(spec, None))
    result = beam.search(
        shown, outputs, library, seed=0, width=width, seconds=60, attempts=attempts
    )
    found = (digest(result.program), result.termination, result.attempts, result.depth)
    assert found == pinned
    assert result.fits == (() if result.program is None else (result.program,))


def test_collecting_fits_keeps_the_first_and_adds_distinct_later_ones():
    library = beam.Library(words("none", None))
    shown, outputs = ("3 4", "1 9", "-2 5", "0 0"), ("-1", "-8", "-7", "0")
    one = beam.search(shown, outputs, library, seed=0, width=32, seconds=60)
    many = beam.search(
        shown, outputs, library, seed=0, width=32, seconds=60, attempts=20000, fits=4
    )
    assert many.program == one.program == many.fits[0]
    assert len(many.fits) == 4
    assert len(set(many.fits)) == 4  # distinct after expanding words
    assert many.fit_stop == "fits"
    assert many.attempts > one.attempts
    for program in many.fits:
        for given, wanted in zip(shown, outputs, strict=True):
            actual, _ = run_program(program, parse_stack(given, basis=BASIS))
            assert actual == parse_stack(wanted, basis=BASIS)
    spent = beam.search(
        shown, outputs, library, seed=0, width=32, seconds=60, attempts=300, fits=64
    )
    assert spent.fit_stop == "budget"
    assert spent.program == one.program
    assert spent.attempts == 300


def square_task():
    return Task(
        behaviour="square@1", summary="x*x", split="train", task_hash_split="train",
        inputs=("0", "1"), outputs=("0", "1"), held_out_inputs=("3", "-2"),
        held_out_outputs=("9", "4"), program=("dup", "mul"), length=2, examples=2,
        held_out=2, fuel=0, tags=("toy", "traced", "hand-written", "steps-1"),
    )  # fmt: skip


def test_the_shortest_fit_is_chosen_and_every_fit_is_graded():
    task = square_task()
    fits = (("1", "mul", "0", "add"), ("dup", "mul"), ("dup", "dup", "mul", "mul"))
    chosen = choose_fits(task, fits)
    assert [s["solved"] for s in chosen["fit_scores"]] == [False, True, False]
    assert chosen["shortest_index"] == 1
    assert (chosen["solved_first"], chosen["solved_shortest"]) == (False, True)
    assert chosen["solved_oracle"] is True


def test_fit_summary_counts_each_chooser_and_keeps_ungraded_apart():
    rows = [
        {"fits": [["a"], ["b"]], "fit_scores": [{}, {}], "fit_stop": "budget",
         "solved_first": False, "solved_shortest": True, "solved_oracle": True},
        {"fits": [["a"]], "fit_scores": [{}], "fit_stop": "budget",
         "solved_first": True, "solved_shortest": True, "solved_oracle": True},
        {"fits": [["a"], ["b"]], "fit_scores": [{}, {}], "fit_stop": "fits",
         "solved_first": False, "solved_shortest": None, "solved_oracle": None},
        {"fits": [], "solved": False},
    ]  # fmt: skip
    fits = summarize_fits(rows)
    assert fits["first"] == {"solved": 1, "wrong_fits": 2, "ungraded": 0}
    assert fits["shortest"] == {"solved": 2, "wrong_fits": 0, "ungraded": 1}
    assert fits["shortest_vs_first"] == {"gains": 1, "losses": 0, "unpaired": 1}
    assert (fits["tasks_with_fits"], fits["tasks_with_several_fits"]) == (3, 2)


def test_the_empty_program_is_the_first_fit():
    library = beam.Library(words("none", None))
    shown = ("1", "(2 3)", "nil", "-4")
    one = beam.search(shown, shown, library, seed=0, width=16, seconds=60)
    assert (one.program, one.fits, one.attempts) == ((), ((),), 0)
    many = beam.search(
        shown, shown, library, seed=0, width=16, seconds=60, attempts=2000, fits=4
    )
    assert many.program == many.fits[0] == ()
    assert len(set(many.fits)) == len(many.fits) > 1


def test_a_grading_timeout_on_the_first_fit_keeps_the_later_fits(monkeypatch):
    from experiments.learned_words import run

    def slow_first(program, task, **kw):
        if program == ("1", "mul", "0", "add"):
            raise TimeoutError
        return grade(program, task, **kw)

    monkeypatch.setattr(run, "grade", slow_first)
    fits = (("1", "mul", "0", "add"), ("dup", "mul"))
    chosen = choose_fits(square_task(), fits)
    assert [s["solved"] for s in chosen["fit_scores"]] == [None, True]
    assert (chosen["solved_first"], chosen["solved_shortest"]) == (None, True)
    assert chosen["solved_oracle"] is True


def test_a_fit_summary_is_written_even_when_nothing_fit():
    rows = [{"behaviour": "a@1", "band": "2", "termination": "budget",
             "solved": False, "actions": None, "fits": ()}]  # fmt: skip
    fits = summarize(rows, 8)["fits"]
    assert fits["shortest"] == {"solved": 0, "wrong_fits": 0, "ungraded": 0}
    assert "fits" not in summarize(rows, 1)


@pytest.mark.parametrize("bad", [0, beam.MAX_FITS + 1])
def test_an_out_of_range_fit_count_is_rejected_before_any_search(bad):
    with pytest.raises(SystemExit, match="--fits"):
        solve(argparse.Namespace(attempts=None, fits=bad))


def test_a_fit_that_raises_in_grading_keeps_the_others(monkeypatch):
    from experiments.learned_words import run

    def deep_second(program, task, **kw):
        if program == ("dup", "dup", "mul", "mul"):  # stand-in for a deep fold
            raise RecursionError("maximum recursion depth exceeded")
        return grade(program, task, **kw)

    monkeypatch.setattr(run, "grade", deep_second)
    fits = (("dup", "mul"), ("dup", "dup", "mul", "mul"))
    chosen = choose_fits(square_task(), fits)
    assert [s["solved"] for s in chosen["fit_scores"]] == [True, None]
    assert chosen["fit_scores"][1]["ungraded"].startswith("error: RecursionError")
    assert (chosen["solved_first"], chosen["solved_oracle"]) == (True, True)


def fits_cell(
    tmp_path, lib, budget, first, net, unpaired, room, rows, n=None, **config
):
    import json

    from experiments.learned_words import run

    pair = {"gains": max(net, 0), "losses": max(-net, 0), "unpaired": unpaired}
    fits = {
        "first": {"solved": first},
        "shortest_vs_first": pair,
        "oracle_vs_shortest": {"gains": room, "losses": 0, "unpaired": 0},
    }
    width = "1024" if lib == "authored" else "4096"
    registered = {"fits": "8", "slice": "tune", "seed": "0", "width": width}
    digest, count, words_sha = run.REGISTERED_WORDS[lib]
    library = [[op, [op]] for op in run.BASE] + [
        [f"w{i}", ["dup"]] for i in range(n or count)
    ]
    meta = {
        "words_spec": "authored" if lib == "authored" else "words.json",
        "config": registered | config | {"attempts": str(budget)},
        "library": library,
        digest: words_sha,
        "payload_sha256": run.REGISTERED_PAYLOAD,
    }
    path = tmp_path / f"{lib}-{budget}-{len(list(tmp_path.iterdir()))}.json"
    path.write_text(json.dumps(meta | {"summary": {"fits": fits}}))
    rows_of(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def fits_row(task, solved, shortest=None):
    out = {"behaviour": task, "solved": solved}
    return out | ({} if shortest is None else {"solved_shortest": shortest})


def read_fits(files, capsys):
    from experiments.learned_words import run

    run.fits_read(argparse.Namespace(files=files))
    return capsys.readouterr().out.splitlines()


def test_fits_read_applies_the_registered_rules(tmp_path, capsys):
    row = fits_row
    files = [
        # learned: shortest at 250k solves b, which first at 1M misses
        fits_cell(tmp_path, "learned", 250000, 85, 6, 0, 7, [row("a", True, True), row("b", False, True)]),
        fits_cell(tmp_path, "learned", 1000000, 95, 7, 0, 2, [row("a", True), row("b", False)]),
        # authored: an unpaired task could flip rule 1 and rule 2
        fits_cell(tmp_path, "authored", 250000, 90, 6, 1, 0, [row("a", None, None)]),
        fits_cell(tmp_path, "authored", 1000000, 104, 8, 0, 0, [row("a", True)]),
    ]  # fmt: skip
    lines = read_fits(files, capsys)
    assert all(line.startswith("READING: rule ") for line in lines)
    assert len(lines) == 8
    assert lines[0].endswith("95 against 95: reproduced")
    assert files[0].name in lines[0]
    assert lines[1].endswith(": helps")
    assert lines[2].endswith("1 gains, 0 losses, 0 unpaired: worth a budget step")
    assert lines[3].endswith("+2 (0 unpaired) no room")
    assert "+7 (0 unpaired) chooser room" in lines[3]
    assert lines[5].endswith(": inconclusive")
    assert lines[6].endswith("0 gains, 0 losses, 1 unpaired: inconclusive")


def test_fits_read_flags_unregistered_settings_and_skips_a_duplicated_cell(
    tmp_path, capsys
):
    row = [fits_row("a", True, True)]
    files = [
        fits_cell(tmp_path, "learned", 250000, 85, 0, 0, 0, row),
        fits_cell(tmp_path, "learned", 250000, 85, 0, 0, 0, row, fits="2"),
        fits_cell(tmp_path, "learned", 1000000, 95, 0, 0, 0, row),
        fits_cell(tmp_path, "authored", 250000, 90, 0, 0, 0, row, width="4096"),
    ]
    lines = read_fits(files, capsys)
    caveats = [line for line in lines if line.startswith("CAVEAT:")]
    assert any(str(files[1]) in c and "fits 2 not 8" in c for c in caveats)
    assert any(str(files[3]) in c and "width 4096 not 1024" in c for c in caveats)
    duplicate = next(c for c in caveats if "given 2 times" in c)
    assert str(files[0]) in duplicate and str(files[1]) in duplicate
    learned = next(line for line in lines if "rule 0, learned" in line)
    assert "250k missing" in learned and "1000k [" in learned
    assert any("rule 1, learned: not read" in line for line in lines)
    # A mismatched but single cell is still read, with its caveat above.
    assert any("rule 0, authored: 250k [" in line for line in lines)


def test_rule_three_is_read_for_the_cell_that_passes_rule_zero(tmp_path, capsys):
    row = [fits_row("a", True, True)]
    files = [
        fits_cell(tmp_path, "learned", 250000, 85, 0, 0, 7, row),
        fits_cell(tmp_path, "learned", 1000000, 94, 0, 0, 7, row),
    ]
    lines = read_fits(files, capsys)
    rule0 = next(line for line in lines if "rule 0, learned" in line)
    assert rule0.endswith("94 against 95: differs, not read")
    assert any("rule 1, learned: not read" in line for line in lines)
    rule3 = next(line for line in lines if "rule 3, learned" in line)
    assert "250k [" in rule3 and "chooser room" in rule3 and "1000k" not in rule3


def test_fits_read_flags_a_cell_searched_with_another_library(tmp_path, capsys):
    row = [fits_row("a", True, True)]
    files = [
        fits_cell(tmp_path, "learned", 250000, 85, 0, 0, 0, row, n=32),
        fits_cell(tmp_path, "learned", 1000000, 95, 0, 0, 0, row),
    ]
    lines = read_fits(files, capsys)
    caveats = [line for line in lines if line.startswith("CAVEAT:")]
    assert caveats == [f"CAVEAT: {files[0]}: words 32 not 64"]
    assert any("rule 1, learned: shortest - first" in line for line in lines)
