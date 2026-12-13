import shutil
from argparse import Namespace

import pytest

from experiments.learned_words import beam
from experiments.learned_words.run import words
from experiments.learned_words.waypoints import (
    cut_points,
    evaluate,
    split_even,
    split_max,
    summarize,
    waypoints,
)
from wandering_light.stack_machine import Config, format_stack, parse_stack
from wandering_light.stack_pbe import BASIS, Task, run_program

ARITH = ("dup", "mul", "1", "add", "dup", "add")  # 2 * (x * x + 1)
SUMSQ = ("[", "dup", "mul", "]", "map", "0", "[", "add", "]", "fold")


@pytest.fixture(scope="module", autouse=True)
def native_engine():
    if shutil.which("c++") is None:
        pytest.skip("native beam requires a C++20 compiler")
    beam.build()


def outputs(program, inputs):
    return tuple(
        format_stack(Config(run_program(program, parse_stack(i, basis=BASIS))[0]))
        for i in inputs
    )


def make_task(program, inputs, held_out, wrong_held_out=False):
    held = outputs(program, held_out)
    if wrong_held_out:
        held = tuple(h.replace("]", "1 ]") for h in held)
    return Task(
        behaviour="toy@1",
        summary="toy",
        split="train",
        task_hash_split="train",
        inputs=inputs,
        outputs=outputs(program, inputs),
        held_out_inputs=held_out,
        held_out_outputs=held,
        program=program,
        length=len(program),
        examples=len(inputs),
        held_out=len(held_out),
        fuel=0,
        tags=("toy", "traced", "hand-written", "steps-2"),
    )


INTS = ("[ 2 ]", "[ 3 ]", "[ -1 ]", "[ 5 ]", "[ 0 ]", "[ 4 ]")
HELD = ("[ 7 ]", "[ -3 ]", "[ 6 ]")


def settings(budget=20_000, max_piece=3, width_rule="fixed"):
    return Namespace(budget=budget, max_piece=max_piece, width_rule=width_rule)


def test_cuts_never_fall_inside_a_quotation():
    assert cut_points(SUMSQ) == [4, 5, 6, 9]
    assert cut_points(ARITH) == [1, 2, 3, 4, 5]
    assert cut_points(("dup",)) == []


def test_even_split_balances_lengths_and_needs_enough_cuts():
    assert split_even(ARITH, 2) == [ARITH[:3], ARITH[3:]]
    pieces = split_even(SUMSQ, 4)
    assert [len(p) for p in pieces] == [4, 2, 3, 1]
    assert sum(pieces, ()) == SUMSQ
    assert split_even(SUMSQ, 6) is None
    assert split_even(ARITH, 1) == [ARITH]


def test_length_cap_split_keeps_an_overlong_quotation_whole():
    pieces = split_max(SUMSQ, 3)
    assert [len(p) for p in pieces] == [4, 2, 3, 1]  # "[ dup mul ]" cannot be cut
    assert split_max(ARITH, 3) == [ARITH[:3], ARITH[3:]]
    assert split_max(ARITH, 6) == [ARITH]


def test_waypoints_are_the_full_stack_after_each_piece():
    points = waypoints([("dup",), ("mul", "1", "add")], ("[ 3 ]", "[ -2 ]"))
    assert points == [
        (["[ 3 ]", "[ -2 ]"], 1),
        (["[ 3 3 ]", "[ -2 -2 ]"], 2),
        (["[ 10 ]", "[ 5 ]"], 1),
    ]


def test_the_engine_returns_its_best_kept_node_when_it_runs_out():
    library = beam.Library(words("none", None))
    shown = ("(3 1 2)", "(5 4)", "(7 9 8 1)", "(2)")
    products = ("6", "20", "504", "2")
    runs = [
        beam.search(
            shown, products, library, seed=0, width=64, seconds=30, attempts=500
        )
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert runs[0].program is None
    assert runs[0].partial  # some node was kept
    for given in shown:  # and the partial program is legal where the beam ran it
        assert not isinstance(
            run_program(runs[0].partial, parse_stack(given, basis=BASIS)), str
        )
    found = beam.search(("1",), ("2",), library, seed=0, width=8, seconds=30)
    assert found.partial == found.program


def test_oracle_and_control_solve_a_short_task_and_compose_pieces():
    task = make_task(ARITH, INTS, HELD)
    library = beam.Library(words("none", None))
    for arm, k in (("oracle", 1), ("oracle", 2), ("oracle", "L"), ("control", 2)):
        row = evaluate(task, ARITH, library, 64, arm, k, settings())
        assert row["outcome"] == "solved", (arm, k, row)
    row = evaluate(task, ARITH, library, 64, "oracle", 3, settings())
    assert [s["ops"] for s in row["stages"]] == [2, 2, 2]
    assert all(s["found"] for s in row["stages"])
    assert row["stages"][0]["height"] == 1  # "dup mul" leaves x*x


def test_width_rule_and_budget_split_across_stages():
    task = make_task(ARITH, INTS, HELD)
    library = beam.Library(words("none", None))
    row = evaluate(
        task, ARITH, library, 1024, "oracle", 4, settings(width_rule="scaled")
    )
    assert (row["width"], row["stage_budget"], row["n_stages"]) == (256, 5000, 4)
    assert all(s["attempts"] <= 5000 for s in row["stages"])


def test_ineligible_and_held_out_failures_are_reported_apart():
    library = beam.Library(words("none", None))
    short = ("dup", "mul")
    row = evaluate(
        make_task(short, INTS, HELD), short, library, 64, "oracle", 4, settings()
    )
    assert (row["eligible"], row["outcome"], row["stages"]) == (
        False,
        "not_eligible",
        [],
    )
    control = evaluate(
        make_task(short, INTS, HELD), short, library, 64, "control", 4, settings()
    )
    assert control["eligible"] is False
    assert control["outcome"] == "solved"  # the control runs regardless
    wrong = make_task(ARITH, INTS, HELD, wrong_held_out=True)
    row = evaluate(wrong, ARITH, library, 64, "oracle", 2, settings())
    assert (row["outcome"], row["solved"]) == ("held_out_fail", False)


def test_summary_counts_breaks_and_matched_set():
    base = {"library": "none", "band": "2", "witness_ops": 12, "eligible": True}
    rows = [
        base | {"behaviour": "a", "arm": "oracle", "k": 4, "solved": True,
                "outcome": "solved", "stages": [{"ops": 3, "height": 2, "found": True}]},
        base | {"behaviour": "b", "arm": "oracle", "k": 4, "solved": False,
                "outcome": "not_found", "missing": [1],
                "stages": [{"ops": 3, "height": 2, "found": True},
                           {"ops": 3, "height": 1, "found": False}]},
        base | {"behaviour": "c", "arm": "oracle", "k": 4, "solved": None,
                "outcome": "not_eligible", "eligible": False, "stages": []},
    ]  # fmt: skip
    summary = summarize(rows)
    rates = summary["rates"]["none oracle k=4"]
    assert rates["all"] == [1, 2]
    assert rates["matched k=4"] == [1, 2]
    assert rates["ops 11-20"] == [1, 2]
    assert summary["outcomes"]["none oracle k=4"]["missing: only last"] == 1
    assert summary["pieces"]["none height 2+ ops 3"] == [2, 2]
    assert summary["pieces"]["none height 1 ops 3"] == [0, 1]
