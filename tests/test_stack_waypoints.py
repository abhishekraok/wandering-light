import hashlib
import shutil
from argparse import Namespace

import pytest

from experiments.learned_words import beam
from experiments.learned_words.run import words
from experiments.learned_words.waypoints import (
    continue_from,
    cut_points,
    evaluate,
    solve,
    split_even,
    split_max,
    summarize,
    waypoints,
)
from wandering_light.stack_machine import Config, Int, Lst, format_stack, parse_stack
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
    return Namespace(budget=budget, max_piece=max_piece, width_rule=width_rule, seed=0)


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
        beam.search_partials(
            shown, products, library, seed=0, width=64, seconds=30, attempts=500
        )
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    result, partials = runs[0]
    assert result.program is None
    assert 1 <= len(partials) <= beam.MAX_PARTIALS  # nodes were kept
    for given in shown:  # and the best is legal where the beam ran it
        assert not isinstance(
            run_program(partials[0], parse_stack(given, basis=BASIS)), str
        )
    found, partials = beam.search_partials(
        ("1",), ("2",), library, seed=0, width=8, seconds=30
    )
    assert partials == (found.program,)
    # Plain searches (run.py's) carry no partials: their rows are unchanged.
    assert "partials" not in beam.Result._fields
    assert beam.search(shown, products, library, seed=0, width=64, seconds=30,
                       attempts=500) == result  # fmt: skip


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


def row(behaviour, arm, k, solved, **extra):
    base = {"library": "none", "band": "2", "witness_ops": 12, "eligible": True,
            "stage_budget": 1000, "width": 64}  # fmt: skip
    return base | {"behaviour": behaviour, "arm": arm, "k": k, "solved": solved,
                   "outcome": {True: "solved", False: "not_found"}.get(solved, "timeout"),
                   "stages": []} | extra  # fmt: skip


def stage(found, ops=3, high=2, termination=None):
    return {"ops": ops, "height": high, "found": found,
            "termination": termination or ("found" if found else "budget")}  # fmt: skip


def test_summary_counts_breaks_and_matched_set():
    rows = [
        row("a", "oracle", 4, True, stages=[stage(True)]),
        row("b", "oracle", 4, False, missing=[1],
            stages=[stage(True), stage(False, high=1)]),
        row("c", "oracle", 4, None, eligible=False, outcome="not_eligible"),
    ]  # fmt: skip
    summary = summarize(rows)
    rates = summary["rates"]["none oracle k=4"]
    assert rates["all"] == [1, 2]
    assert rates["matched"] == [1, 2]
    assert rates["ops 11-20"] == [1, 2]
    assert summary["outcomes"]["none oracle k=4"]["missing: only last"] == 1
    assert summary["pieces"]["none height 2+ ops 3"] == [2, 2]
    assert summary["pieces"]["none height 1 ops 3"] == [0, 1]


def test_pieces_are_tallied_even_when_the_composed_program_is_ungraded():
    rows = [row("a", "oracle", 2, None, stages=[stage(True), stage(True)])]
    assert summarize(rows)["pieces"]["none height 2+ ops 3"] == [2, 2]
    timed_out = [
        row("a", "oracle", 2, None, stages=[stage(False, termination="timeout")])
    ]
    assert summarize(timed_out)["pieces"] == {}  # an unfinished search is not a miss


def test_comparisons_use_tasks_graded_and_eligible_in_both_arms():
    rows = [
        row("a", "oracle", 1, False), row("a", "oracle", 2, True), row("a", "control", 2, False),
        row("b", "oracle", 1, True), row("b", "oracle", 2, None), row("b", "control", 2, True),
        row("c", "oracle", 1, False), row("c", "oracle", 2, None, eligible=False),
        row("c", "control", 2, True, eligible=False),
    ]  # fmt: skip
    summary = summarize(rows)
    assert summary["rates"]["none control k=2"]["all"] == [1, 2]  # c is not eligible
    versus = summary["paired"]["none oracle k=2 vs direct"]
    assert (versus["tasks"], versus["dropped"], versus["gains"]) == (1, 2, 1)
    control = summary["paired"]["none control k=2 vs direct"]
    assert (control["tasks"], control["dropped"]) == (2, 1)
    assert summary["matched_tasks"] == {"none": 0}  # no k=4 arm here


def test_the_control_continues_from_the_best_partial_that_runs_everywhere():
    given = ["[ (1 2) ]", "[ nil ]"]
    rank, partial, stacks = continue_from([("uncons",), ("dup",)], given)
    assert (rank, partial, stacks) == (1, ("dup",), ["[ (1 2) (1 2) ]", "[ nil nil ]"])
    assert continue_from([("uncons",)], given) == (None, (), given)


def test_one_stage_arms_search_the_task_itself_and_agree():
    task = make_task(ARITH, INTS, HELD)
    library = beam.Library(words("none", None))
    cap = settings(max_piece=6)
    direct = evaluate(task, ARITH, library, 64, "oracle", 1, cap)
    one_piece = evaluate(task, ARITH, library, 64, "oracle", "L", cap)
    control = evaluate(task, ARITH, library, 64, "control", "L", cap)
    assert direct["n_stages"] == one_piece["n_stages"] == control["n_stages"] == 1
    for other in (one_piece, control):
        assert other["program"] == direct["program"]
        assert other["stages"][0]["attempts"] == direct["stages"][0]["attempts"]
    # A witness that does not match the task cannot steer the direct search.
    wrong = evaluate(task, ("dup", "add"), library, 64, "oracle", 1, cap)
    assert wrong["program"] == direct["program"]


@pytest.mark.parametrize("stop", ["timeout", "arena", "unsupported", "error", "new"])
def test_a_stage_that_did_not_run_to_its_end_leaves_the_arm_ungraded(monkeypatch, stop):
    task = make_task(ARITH, INTS, HELD)
    library = beam.Library(words("none", None))
    stopped = beam.Result(None, None, stop, 10, 1)
    monkeypatch.setattr(beam, "search", lambda *a, **k: stopped)
    monkeypatch.setattr(beam, "search_partials", lambda *a, **k: (stopped, ()))
    for arm in ("oracle", "control"):
        row_ = evaluate(task, ARITH, library, 64, arm, 2, settings())
        assert (row_["solved"], row_["outcome"]) == (None, f"incomplete: {stop}")
        assert row_["stages"][0]["termination"] == stop
    rows = [
        evaluate(task, ARITH, library, 64, "oracle", 2, settings()) | {"library": "x"}
    ]
    assert summarize(rows)["pieces"] == {}  # not counted as a piece search


def test_tiny_deadlines_return_a_timeout_and_only_stored_partials():
    library = beam.Library(words("authored", None))
    shown = ("(3 1 2)", "(5 4)", "(7 9 8 1)", "(2)")
    for seconds in (0.001, 0.002, 0.003, 0.005, 0.008, 0.013, 0.021):
        result, partials = beam.search_partials(
            shown, ("6", "20", "504", "2"), library, seed=0, width=4096,
            seconds=seconds)  # fmt: skip
        assert result.termination in {"timeout", "found", "exhausted"}
        for partial in partials:
            for given in shown:
                assert not isinstance(
                    run_program(partial, parse_stack(given, basis=BASIS)), str
                )


def digest(program):
    if program is None:
        return None
    return hashlib.sha256(" ".join(program).encode()).hexdigest()[:16]


# Recorded with the engine at e1d3ef2, before multi-item goals were scored by
# value. A one-item goal must keep that code path: these must never move.
SINGLE_ITEM_PINS = [
    ("none", ("(2 3)", "(7 -1)", "(8 5)", "(-3 -9)", "(1 4 3)", "nil"),
     ("5", "6", "13", "-12", "8", "0"), 64, 20000,
     (None, "budget", 20000, 13, "fbede46b8a14bdab")),
    ("none", ("2", "3", "-1", "5", "0", "4"), ("5", "10", "2", "26", "1", "17"),
     16, 20000, ("2f2848e9709922e7", "found", 993, 4, "2f2848e9709922e7")),
    ("none", ("3 4", "1 9", "-2 5", "0 0"), ("-1", "-8", "-7", "0"), 32, 20000,
     ("ddc6e2b224d0fd82", "found", 14, 1, "ddc6e2b224d0fd82")),
    ("none", ("(3 1 2)", "(5 4)", "(7 9 8 1)", "(2)"), ("6", "20", "504", "2"),
     64, 3000, (None, "budget", 3000, 4, "3b0da4e1f94b9903")),
    ("authored", ("-4", "3", "-7", "0"), ("8", "6", "14", "0"), 64, 20000,
     (None, "budget", 20000, 4, "0da3a80ad938992e")),
    ("authored", ("(3 1 2)", "(5 4)", "(7 9 8 1)", "(2)"),
     ("(1 2 3)", "(4 5)", "(1 7 8 9)", "(2)"), 256, 50000,
     ("9058af9e8e6ba0c0", "found", 115, 1, "9058af9e8e6ba0c0")),
]  # fmt: skip


@pytest.mark.parametrize(
    ("spec", "shown", "outputs", "width", "attempts", "pinned"), SINGLE_ITEM_PINS
)
def test_single_item_goals_search_exactly_as_before(
    spec, shown, outputs, width, attempts, pinned
):
    library = beam.Library(words(spec, None))
    result, partials = beam.search_partials(
        shown, outputs, library, seed=0, width=width, seconds=60, attempts=attempts
    )
    found = (digest(result.program), result.termination, result.attempts)
    assert (*found, result.depth, digest(partials[0] if partials else None)) == pinned
    plain = beam.search(
        shown, outputs, library, seed=0, width=width, seconds=60, attempts=attempts
    )
    assert plain == result


def test_a_two_item_goal_is_scored_by_its_lower_item_too():
    goals = ["[ 5 7 ]", "[ 1 2 ]"]
    right_lower = ["[ 5 8 ]", "[ 1 3 ]"]
    wrong_lower = ["[ 100 8 ]", "[ -50 3 ]"]  # same tops, wrong items beneath
    assert beam.score(right_lower, goals) < beam.score(wrong_lower, goals)
    assert beam.score(goals, goals) == 0
    assert beam.score(["[ 5 7 0 ]"], ["[ 5 7 ]"]) > beam.score(["[ 5 7 ]"], ["[ 5 7 ]"])
    assert beam.score(["[ 7 ]"], ["[ 5 7 ]"]) > beam.score(["[ 4 7 ]"], ["[ 5 7 ]"])


def test_the_control_skips_a_partial_whose_stacks_the_engine_cannot_read():
    big = ["[ (" + " ".join(map(str, range(100))) + ") ]"]
    rank, partial, stacks = continue_from([("dup", "cat"), ("dup",)], big)
    assert (rank, partial) == (1, ("dup",))  # 200 items is over the list limit
    assert beam.readable(stacks)
    assert not beam.readable(["[ (" + " ".join(map(str, range(200))) + ") ]"])


def test_the_height_ratio_compares_pieces_within_equal_budget_and_width():
    def oracle(behaviour, budget, found, high):
        stages = [stage(found, high=high)]
        return row(behaviour, "oracle", 2, found, stages=stages, missing=[] if found
                   else [0], stage_budget=budget, width=64)  # fmt: skip

    rows = [
        oracle("a", 1000, True, 1), oracle("b", 1000, False, 2),
        oracle("c", 1000, True, 2), oracle("d", 1000, True, 1),
        oracle("e", 9000, True, 2), oracle("f", 9000, True, 2),  # no 1-item peer
    ]  # fmt: skip
    ratio = summarize(rows)["height_ratio"]["none"]
    assert ratio["within_groups"] == 0.5  # 1 of 2 against 2 of 2, one group
    assert (ratio["groups_with_both"], ratio["pieces_in_them"]) == (1, 4)
    assert ratio["pooled"] == 0.75  # 3 of 4 against 2 of 2


def test_the_height_ratio_matches_exact_piece_lengths_and_skips_empty_goals():
    def oracle(behaviour, ops, found, high):
        stages = [stage(found, ops=ops, high=high)]
        return row(behaviour, "oracle", 2, found, stages=stages, missing=[] if found
                   else [0], stage_budget=1000, width=64)  # fmt: skip

    rows = [
        oracle("a", 16, True, 1),
        oracle("b", 80, False, 3),
        oracle("c", 3, True, 0),
    ]
    summary = summarize(rows)
    ratio = summary["height_ratio"]["none"]
    assert ratio["groups_with_both"] == 0  # 16 and 80 ops never share a group
    assert ratio["within_groups"] is None
    assert ratio["height_0_pieces"] == 1
    assert summary["pieces"]["none height 2+ ops 16"] == [0, 1]  # display caps at 16
    assert summary["pieces"]["none height 0 ops 3"] == [1, 1]


def test_the_limit_check_is_bounded_and_agrees_with_the_engine():
    bound = beam.limits()
    assert bound.height >= 1 and bound.length >= 1
    over = parse_stack(
        "[ (" + " ".join(["1"] * (bound.length + 1)) + ") ]", basis=BASIS
    )
    at = parse_stack("[ (" + " ".join(["1"] * bound.length) + ") ]", basis=BASIS)
    assert not beam.within_limits([over])
    assert beam.within_limits([at])
    nested = "nil"
    for _ in range(bound.depth):
        nested = f"({nested})"
    too_deep = parse_stack(f"[ {nested} ]", basis=BASIS)
    assert not beam.within_limits([too_deep])
    assert not beam.readable([format_stack(Config(too_deep))])
    tall = parse_stack("[ " + " ".join(["1"] * (bound.height + 1)) + " ]", basis=BASIS)
    assert not beam.within_limits([tall])
    huge = (Lst((Int(1),) * 10**6),)  # rejected on its length, never walked
    assert not beam.within_limits([huge])


def test_an_out_of_range_seed_is_rejected_before_any_search(tmp_path):
    args = Namespace(seed=-1, witnesses=None, payload=None)
    with pytest.raises(SystemExit, match="seed"):
        solve(args)
    args.seed = 1 << 64
    with pytest.raises(SystemExit, match="seed"):
        solve(args)
