import json
from collections import Counter
from types import SimpleNamespace

import pytest

from experiments.traced_fragments.library import induce, learned_words
from experiments.traced_fragments.words import expand_path, vocabulary
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


def examples(actions, *, prefix="task"):
    return [(SimpleNamespace(behaviour=f"{prefix}-{i}"), actions) for i in range(3)]


@pytest.mark.parametrize(
    ("actions", "pattern", "signature", "parts", "copies", "shown"),
    [
        (
            ["copy-0", "sum", "copy-0", "len", "div"],
            ("div", ("sum", (0,)), ("len", (0,))),
            "l",
            ["sum", "len", "div"],
            (0,),
            [("(5 7 9)", "7"), ("(-5 4)", "-1")],
        ),
        (
            ["copy-1", "sum", "copy-0", "2", "add", "div"],
            ("div", ("sum", (0,)), ("add", ("2",), (1,))),
            "li",
            ["sum", "2", "add", "div"],
            (1, 0),
            [("(3 7 20) 3", "6"), ("(-10 5) 1", "-2")],
        ),
    ],
)
def test_induced_word_replays_shared_and_distinct_typed_arguments(
    actions, pattern, signature, parts, copies, shown
):
    training = examples(actions)
    rows, extra, compression = induce(iter(training), limit=1)

    assert rows == [(task, Counter({"learn-0": 1})) for task, _ in training]
    assert compression == 1 - (len(copies) + 1) / len(actions)
    assert extra[0]["pattern"] == pattern
    assert extra[0]["parts"] == parts
    assert extra[0]["uses"] == len(training)
    assert extra[0]["saved"] == (len(actions) - 1 - len(copies)) * len(training) - len(
        actions
    )

    learned = learned_words(json.loads(json.dumps(extra)))
    assert learned == [extra[0]["word"]]
    assert (learned[0].name, learned[0].args, learned[0].cost, learned[0].commutes) == (
        "learn-0",
        signature,
        13,
        False,
    )
    words = vocabulary(lift=True) + learned
    path = [*(len(words) + position for position in copies), len(words) - 1]
    program, _ = expand_path(path, words, height=len(copies))
    for given, wanted in shown:
        actual, _ = run_program(program, parse_stack(given, basis=BASIS))
        assert actual == parse_stack(wanted, basis=BASIS)


def test_library_ranking_is_deterministic_and_keeps_first_task_label():
    inc = ["copy-0", "inc", "inc", "inc"]
    dec = ["copy-0", "dec", "dec", "dec"]
    training = examples(inc, prefix="inc") + examples(dec, prefix="dec")
    rows, extra, compression = induce(training, limit=2)

    assert [entry["parts"] for entry in extra] == [["dec"] * 3, ["inc"] * 3]
    assert [entry["word"].name for entry in extra] == ["learn-0", "learn-1"]
    assert [counts for _, counts in rows] == [
        Counter({"learn-1": 1}),
    ] * 3 + [Counter({"learn-0": 1})] * 3
    assert induce([*training, (training[0][0], dec)], limit=2) == (
        rows,
        extra,
        compression,
    )
    assert induce(reversed(training), limit=2) == (rows[::-1], extra, compression)
