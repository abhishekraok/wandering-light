from dataclasses import replace

import pytest

from experiments.traced_fragments import library, policy
from experiments.traced_fragments.migrate import (
    Demonstration,
    demonstrate,
    recover,
    transfer,
)
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.stream import Shown
from experiments.traced_fragments.words import Word, vocabulary
from wandering_light.stack_machine import Int, Lst

WORDS = {w.name: w for w in vocabulary()}
DOUBLE = Word("twice", "i", 11, ("dup", "add"), False)


def test_learned_calls_survive_reuse_and_can_teach_the_next_policy():
    base = [WORDS["add"]]
    lessons = demonstrate([DOUBLE])
    assert lessons == demonstrate([DOUBLE])
    assert not hasattr(lessons[0], "body")
    learned = recover(base, lessons, attempts=30)
    row = learned["twice"]
    assert row.actions == ("copy-0", "copy-0", "add")
    assert row.word.cost == DOUBLE.cost
    assert Probe()(row.word.body, [(Int(47),)]) == [Int(94)]
    archive = [
        (Shown(str(x), "train", (str(x),), (str(4 * x),)), ["copy-0", "twice", "twice"])
        for x in range(1, 9)
    ]
    menu, kept = transfer(base, learned, archive)
    assert menu == [*base, row.word] and kept == archive
    paths, extra, fraction = library.compress_paths(kept, 3, base_words=menu)
    assert extra and fraction > 0
    assert all("twice" in op["parts"] for op in extra)
    assert Probe()(library.learned_words(extra)[0].body, [(Int(17),)]) == [Int(68)]
    words = menu + library.learned_words(extra)
    model = policy.fit_pcg(library.counts(paths), words, 16)
    assert model["weight"].shape[1] == len(words)


def test_counterexample_retries_and_partial_knowledge_is_checked_in_context():
    base = [WORDS["neg"], WORDS["abs"]]
    pairs = tuple(((Int(x),), Int(abs(x))) for x in (2, 3, -5))
    lesson = Demonstration("magnitude", "i", pairs, (0, 1), 9)
    learned = recover(base, [lesson], attempts=20)
    row = learned["magnitude"]
    assert row.shown == (0, 1, 2)
    assert row.actions == ("copy-0", "abs")
    short = recover(base, [lesson], attempts=1)["magnitude"]
    assert short.attempts == 1 and short.word is None
    weak = recover(base, [replace(lesson, examples=pairs[:2])])
    assert weak["magnitude"].actions == ("copy-0",)
    task = Shown("input", "train", ("-5",), ("5",))
    old = (task, ["copy-0", "magnitude"])
    safe = (task, ["copy-0", "abs"])
    gone = (task, ["copy-0", "unknown"])
    assert transfer(base, weak, [safe, old, gone])[1] == [safe]
    assert transfer(base, learned, [safe, old, gone])[1] == [safe, old]
    assert transfer(base, recover(base, []), [safe]) == (base, [safe])


def test_dummy_input_must_be_replaced_before_a_constant_can_be_used():
    zero = demonstrate([WORDS["0"]])
    sub = WORDS["sub"]
    missing = recover([sub], zero, attempts=25)["0"]
    assert missing.word is None and missing.reason == "needs-input"
    one = WORDS["1"]._replace(cost=20)
    row = recover([sub, one], zero, attempts=25)["0"]
    assert row.actions == ("1", "1", "sub")
    assert row.shown == (0,) and row.word.args == ""
    assert Probe()(row.word.body, [()]) == [Int(0)]


def test_mixed_argument_order_and_failing_calls():
    at = WORDS["at"]
    template = at._replace(name="lookup")
    lessons = demonstrate([template])
    assert lessons[0].args == "li"
    for (xs, i), _ in lessons[0].examples:
        assert isinstance(xs, Lst) and isinstance(i, Int)
        assert xs.items
    available = [at]
    learned = recover(available, lessons, attempts=250)
    assert learned["lookup"].word is not None
    task = Shown("first", "train", ("[ ( 4 7 ) 0 ]",), ("4",))
    archive = [(task, ["copy-1", "copy-0", "lookup"])]
    assert transfer(available, learned, archive)[1] == archive


def test_validation_and_unobservable_lesson():
    lesson = demonstrate([DOUBLE])[0]
    with pytest.raises(ValueError, match="reserved"):
        recover([DOUBLE], [lesson])
    with pytest.raises(ValueError, match="indices"):
        recover([WORDS["add"]], [replace(lesson, shown=(0, 0))])
    with pytest.raises(ValueError, match="attempt"):
        recover([WORDS["add"]], [lesson], attempts=0)
    row = recover([WORDS["add"]], [replace(lesson, shown=())])["twice"]
    assert row.reason == "insufficient" and row.word is None


def test_probe_refusal_on_a_shown_input_ends_the_lesson(monkeypatch):
    # A full program can use more fuel than the probe allows even when
    # search successfully executed each of its parts.
    evidence = demonstrate([DOUBLE])
    monkeypatch.setattr(Probe, "__call__", lambda _, body, xs: [None] * len(xs))
    trial = recover([WORDS["add"]], evidence)["twice"]
    assert trial.word is None and trial.reason == "failed-replay"
    assert trial.shown == evidence[0].shown


def test_new_functions_keep_the_names_of_existing_repairs_distinct():
    base = [DOUBLE._replace(name="learn-0")]
    archive = [
        (
            Shown(str(x), "train", (str(x),), (str(4 * x),)),
            ["copy-0", "learn-0", "learn-0"],
        )
        for x in range(8)
    ]
    paths, extra, _ = library.compress_paths(archive, 1, base_words=base)
    assert library.learned_words(extra)[0].name == "learn-1"
    assert all(path == ["copy-0", "learn-1"] for _, path in paths)
