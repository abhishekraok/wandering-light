import pytest

from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.reductions import _pairs, learn_merges
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_machine import Int


def menu(*names):
    return [w for w in vocabulary() if w.name in names]


def body(name):
    return menu(name)[0].body


def test_discover_merge_and_combine_new_results_in_order():
    practice = [[1, 1, 2, 1], [2, 3, 4]]
    fresh = [[-1, 4, -2], [0, 0, 5, 1]]
    results = learn_merges(
        menu("add", "mul"),
        {"total": body("sum"), "length": body("len")},
        iter(practice),
        check=(iter(fresh),),
        min_streams=2,
        limits=(100,),
    )
    assert list(results) == ["total", "length"]
    for row in results.values():
        assert row.reason == "ok" and row.both and row.word.args == "ii"
        assert row.actions[-1] == "add"
        assert Probe()(row.word.body, [(Int(-3), Int(2))]) == [Int(-1)]


def test_pairs_keep_first_interval_and_split_order():
    streams = [tuple(map(Int, row)) for row in [[1, 2, 3, 4], [3, 4, 5]]]
    pairs, reason = _pairs(Probe(), body("sum"), streams, 1)
    assert reason == "ok"
    assert [(a.value, b.value) for a, b in pairs] == [
        (1, 2),
        (2, 3),
        (3, 4),
        (1, 5),
        (3, 3),
        (2, 7),
        (5, 4),
        (1, 9),
        (3, 7),
        (6, 4),
        (4, 5),
        (3, 9),
        (7, 5),
    ]


def test_same_chunk_answers_can_require_incompatible_totals():
    # Both singleton pairs have squared sums (1, 1), but the totals are 0 and 4.
    result = learn_merges(
        menu("add"), {"square": body("sum") + body("sq")}, [[1, -1], [1, 1]]
    )
    row = result["square"]
    assert row.reason == "contradiction" and row.word is None and not row.attempts


def test_partial_streams_are_dropped_whole_and_singletons_give_no_pairs():
    programs = {"pick": body("second"), "identity": (), "total": body("sum")}
    out = learn_merges(menu("add"), programs, [[3, 4], [8, 2]], min_streams=2)
    assert out["pick"].reason == out["identity"].reason == "coverage"
    assert out["total"].word
    short = learn_merges(menu("add"), programs, [[2], [], [3, 4]], min_streams=2)
    assert short["total"].reason == "coverage"
    assert learn_merges(menu("add"), programs, [[2]])["total"].reason == "coverage"
    with pytest.raises(ValueError, match="min_streams"):
        learn_merges(menu("add"), programs, [], min_streams=0)


def test_check_rejects_without_retraining_or_exposing_a_word():
    # Multiplication fits 2 + 2 but fails on the second fresh panel.
    args = menu("mul"), {"total": body("sum")}, [[2, 2]]
    fit = learn_merges(*args)["total"]
    assert fit.word and not fit.both
    held = learn_merges(*args, check=([[2, 2]], [[1, 2]]))["total"]
    assert held.word is None and held.reason == "check-differs"
    assert (held.attempts, held.actions) == (fit.attempts, fit.actions)
    assert learn_merges(*args, check=([],))["total"].reason == "check-coverage"


def test_projection_and_constant_are_taught_without_both_witnesses():
    routines = {"left": body("head"), "right": body("last"), "one": ("drop", "1")}
    out = learn_merges(menu("1"), routines, [[1, 2, 1, 3]], check=([[4, 5, 6]],))
    for row in out.values():
        assert row.word and not row.both
