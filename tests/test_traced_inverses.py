from types import SimpleNamespace

from experiments.learned_words.run import tuning
from experiments.traced_fragments.inverses import (
    align,
    argument_pools,
    questions,
    recoverable,
    teach,
)
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary
from experiments.world_behaviours import dev_split
from wandering_light.stack_machine import Int


def test_argument_groups_are_disjoint_and_training_only():
    train, tune = (
        next(str(i) for i in range(200) if tuning(str(i)) == v) for v in (False, True)
    )

    def task(split, name, start):
        return SimpleNamespace(
            split=split,
            behaviour=name,
            inputs=tuple(str(i) for i in range(start, start + 60)),
            outputs=("5",),
            held_out_inputs=("9999",),
            held_out_outputs=("9999",),
        )

    held_out = next(b for b in dev_split.dev_ids() if not tuning(b))
    tasks = [task("train", train, 0)]
    expected = argument_pools(tasks, 12)
    assert expected == argument_pools(
        [
            *tasks,
            task("train", tune, 200),
            task("dev", train, 500),
            task("train", held_out, 700),
        ],
        12,
    )
    a, b = (set(p["i"]) for p in expected)
    assert a and b and not a & b
    assert all(0 <= x.value < 60 for x in a | b)


def test_bound_charges_collisions_and_repeated_inputs():
    same = (Int(7),)
    assert (
        recoverable(
            [(same, Int(2)), (same, Int(3)), (same, Int(3)), ((Int(2),), Int(0))]
        )
        == 0.75
    )


def test_a_word_can_teach_the_solver_how_to_undo_it():
    words = [w for w in vocabulary() if w.name in {"inc", "dec", "add", "sub"}]
    probe = Probe()
    solver = Solver(words, lazy=True, cache_calls=True)
    pools = [{"i": [Int(i) for i in range(a, a + 32)]} for a in (10, 100)]
    tasks = list(questions(words, pools, probe, 3))
    index = next(j for j, w in enumerate(words) if w.name == "inc")
    q = next(t for t in tasks if t[0] == (index, 0, "i"))
    work, rule = teach(q, solver, probe, 1000, 3)
    assert 0 < work <= 1000 and rule["validation"] == 1
    assert rule["actions"] == ["copy-0", "dec"]
    assert align([rule], list(reversed(words)))[0][0] == len(words) - 1 - index
    replacement = words[index]._replace(body=("1", "sub"))
    assert not align([rule], [replacement])
    assert not align([rule], [words[index]._replace(args="l")])
    # A missing leading rule must not renumber the surviving one.
    menu = [rule | {"forward": replacement.body}, rule]
    for library in ([words[index]], list(reversed(words))):
        aligned = Solver(library, inverses=align(menu, library))
        row = aligned.solve(("6", "8"), ("7", "9"), attempts=2, joins=1)
        assert row["joined"] and row["inverse_rule"] == 1
    # The solver still finds the same fit on the teaching set.
    # Wrong reconstruction on a separate pool rules it out.
    key, train, validation = q
    altered = [(xs, Int(-8)) for xs, _ in validation]
    assert teach((key, train, altered), solver, probe, 1000, 3) == (work, None)
