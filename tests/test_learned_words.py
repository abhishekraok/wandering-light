import shutil

import pytest

from experiments.learned_words import beam
from experiments.learned_words.run import mine, words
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
    assert runs[0].attempts == 501
