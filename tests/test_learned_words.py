import argparse
import shutil

import pytest

from experiments.learned_words import beam
from experiments.learned_words.prune import keep
from experiments.learned_words.run import (
    cell_record,
    companions,
    comparable,
    fresh,
    mine,
    mine_command,
    rows_of,
    sha256,
    summarize,
    words,
)
from wandering_light.macro_actions import expand_program
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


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
