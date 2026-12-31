from types import SimpleNamespace

import numpy as np
import pytest

from experiments.traced_fragments import policy, symbolic
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


def menu(names):
    words = {w.name: w for w in vocabulary()}
    return [words[k] for k in names]


@pytest.mark.parametrize(("bits", "correct"), [(None, False), (4, False), (3, True)])
def test_revise_calls_and_recompile_after_discarding_examples(bits, correct):
    def examples():
        for i in range(1, 8):
            task = SimpleNamespace(
                behaviour=i, inputs=(str(i),), outputs=(str((i + 1) ** 2),)
            )
            yield task, [-1, 2, 0]

    plan = symbolic.fit(examples(), {2: "i", 0: "i"}, 4, bits=bits, correct=correct)
    planner = plan.prepare()
    words = menu(["sq", "inc", "dec", "len"])
    partial = planner.bind(words, {2: 1})
    early = planner.bind(words, {2: 2, 0: 0})
    revised = planner.bind(words, {2: 1, 0: 0})
    assert partial.words == words
    assert len(revised.words) == len(words) + 1
    for system, value in [(early, "9"), (revised, "25")]:
        actual, _ = run_program(system.words[-1].body, parse_stack("4", basis=BASIS))
        assert actual == parse_stack(value, basis=BASIS)
        assert len(system(("4",), ("25",))) == len(system.words)
    assert revised(("4",), ("25",))[-1] == early(("4",), ("25",))[-1]
    assert revised(("",), ("25",)) == [w.cost for w in revised.words]
    with pytest.raises(ValueError, match="incompatible"):
        planner.bind(words, {2: 3})


def prior_plan(p, templates=()):
    x = policy.features(("2",), ("3",))
    state = {
        "prior": np.log(p),
        "center": x,
        "scale": np.ones(len(x)),
        "weight": np.zeros((len(x), len(p))),
    }
    return symbolic.Plan({0: "i", 1: "i", 2: "i"}, list(templates), state).prepare()


def test_unbound_names_and_aliases_conserve_mass_before_rounding():
    planner = prior_plan([0.05, 0.05, 0.90])
    words = menu(["inc", "sq", "dec"])
    assert planner.bind(words, {})(("2",), ("3",)) == [3, 3, 3]
    assert planner.bind(words, {0: 1, 1: 1})(("2",), ("3",)) == [3, 5, 3]
    assert planner.bind(words, {0: 1, 1: 1, 2: 2})(("2",), ("3",)) == [24, 5, 3]
    assert planner.bind(words, {0: 1})(("2",), ("3",)) == [3, 6, 3]


def test_template_priority_counts_distinct_names():
    tree = ("op0", ("op0", ("op1", (0,))))
    planner = prior_plan([0.1, 0.1, 0.3, 0.5], [(tree, "i")])
    assert planner.priorities(("2",), ("3",)) == pytest.approx({0: 0.6, 1: 0.6, 2: 0.3})


def test_ties_share_predictions_with_aliases_and_leave_templates_inactive():
    tree = ("op0", ("op1", (0,)))
    planner = prior_plan([0.1, 0.1, 0.6, 0.2], [(tree, "i")])
    words = menu(["inc", "sq", "dec"])
    offered = {0: [2], 1: [0, 1, 1], 2: [0]}
    bound = planner.bind_candidates(words, offered)
    offered[1].pop(0)
    assert bound.words == words
    assert bound(("2",), ("3",)) == [3, 6, 4]
    # Removing the tie unlocks the template. An explicit singleton is binding.
    committed = planner.bind_candidates(words, offered)
    ordinary = planner.bind(words, {0: 2, 1: 1, 2: 0})
    assert committed.words == ordinary.words
    assert len(committed.words) == len(words) + 1
    assert committed(("2",), ("3",)) == ordinary(("2",), ("3",))
    assert committed(("",), ("3",)) == [w.cost for w in committed.words]


def test_ties_share_only_with_matches_and_unknown_signatures_use_unused_words():
    state = prior_plan([0.02, 0.08, 0.9]).state
    planner = symbolic.Plan({0: "i", 1: "l"}, [], state).prepare()
    words = menu(["inc", "sq", "len"])
    # Share the unknown 0.9 between unused sq and len. Only len accepts lists.
    bound = planner.bind_candidates(words, {0: [0]})
    assert bound(("2",), ("3",)) == [8, 3, 3]
    assert planner.bind_candidates(words, {})(("2",), ("3",)) == [3, 3, 3]
    strong = prior_plan([0.1, 0.1, 0.8])
    assert strong.bind_candidates(words, {})(("2",), ("3",)) == [3, 3, 24]
    for bad in ([], [0, 2], [-1], [3], [0.0], [True, False]):
        with pytest.raises(ValueError, match="incompatible"):
            planner.bind_candidates(words, {0: bad})
    with pytest.raises(ValueError, match="unknown"):
        planner.bind_candidates(words, {2: [0]})
