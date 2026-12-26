from experiments.traced_fragments.explore import (
    MAX_SIZE,
    ROUNDS,
    discover,
    explore,
    size,
)
from experiments.traced_fragments.inverses import align
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.words import Word
from wandering_light.stack_machine import Bool, Int, Lst


def test_exploration_freezes_each_round_and_separates_the_pools():
    words = [
        Word("seed", "", 1, ("0",), False),
        Word("step", "i", 1, ("1", "add"), False),
        Word("alias", "i", 1, ("1", "add"), False),
    ]

    def pools():
        calls = []

        def increment(body, stacks):
            if body == ("0",):
                return [Int(0)]
            calls.append(stacks)
            return [Int(x.value + 1) for (x,) in stacks]

        split = explore(words, increment, seed=0)
        # Neither operation can use the other's new values until the next round.
        for i, batch in enumerate(calls):
            assert all(x.value <= i // 2 for (x,) in batch)
        assert len(calls) == ROUNDS * 2
        return split

    a, b = pools()
    assert [a, b] == pools()
    assert a["i"] and b["i"] and set(a["i"]).isdisjoint(b["i"])
    assert size(Lst((Int(0),) * (MAX_SIZE - 1))) == MAX_SIZE
    assert size(Lst((Int(0),) * MAX_SIZE)) > MAX_SIZE
    assert size(Lst((Bool(True),))) > MAX_SIZE


def test_recovery_can_reorder_drop_and_reuse_inputs():
    words = [
        Word("halve", "ii", 10, ("drop", "1", "1", "add", "div"), False),
        Word("pair", "ii", 10, ("nil", "swap", "cons", "swap", "cons"), False),
        Word("minus", "ii", 10, ("sub",), False),
        Word("plus", "ii", 10, ("add",), True),
        Word("first", "l", 10, ("uncons", "swap", "drop"), False),
    ]

    def problem(key, example):
        return (
            key,
            [example(i) for i in range(10)],
            [example(i) for i in range(20, 30)],
        )

    cases = [
        problem((0, 0, "ii"), lambda i: ((Int(i), Int(5)), Int(2 * i))),
        problem((1, 0, "li"), lambda i: ((Lst((Int(i), Int(3))), Int(3)), Int(i))),
        problem((2, 1, "ii"), lambda i: ((Int(i), Int(3 * i + 7)), Int(2 * i + 7))),
    ]
    vm = Probe()
    work, rules = discover(words, cases, vm, 0)
    assert [rule["actions"] for rule in rules] == [
        ["copy-1", "copy-1", "plus"],
        ["copy-1", "first"],
        ["copy-0", "copy-1", "minus"],
    ]
    assert all(rule["validation"] == 1 for rule in rules)
    assert len(align(rules, words)) == len(rules)
    # The same first fit is rejected when it fails on the unseen arguments.
    key, demonstrations, checks = cases[0]
    cases[0] = key, demonstrations, [(xs, Int(-42)) for xs, _ in checks]
    assert discover(words, cases, vm, 0) == (work, rules[1:])
