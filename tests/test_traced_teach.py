import pytest

from experiments.traced_fragments import teach as course
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.teach import Lesson, teach
from experiments.traced_fragments.words import Word, vocabulary
from wandering_light.stack_machine import Int, Lst

INC = Word("inc", "i", 14, ("1", "add"), False)


def lesson(name, fn, xs=(-2, 5, 8)):
    return Lesson(name, "i", tuple(((Int(x),), Int(fn(x))) for x in xs))


def test_counterexamples_follow_panel_order_and_constant_needs_one():
    ops = [w for w in vocabulary() if w.name in {"abs", "2"}]
    unsigned = lesson("unsigned", abs, (2, -2, 5, -5))
    constant = lesson("two", lambda _: 2, (3, 7))
    found, two = teach(ops, [unsigned, constant], limits=(30,))
    # The cheapest initial fit just reads x. The first new label was at 2.
    assert found.shown == (0, 2, 1)
    assert found.reason == two.reason == "ok" and two.shown == (0,)


def test_later_round_reuses_a_flat_function_with_only_unspent_attempts():
    harder = lesson("plus4", lambda x: x + 4)
    easier = lesson("plus2", lambda x: x + 2)
    args = [INC], [harder, easier]
    child, parent = teach(*args, limits=(2, 5), count=False)
    assert (parent.level, parent.attempts, parent.word.cost) == (0, 2, 11)
    assert (child.level, child.attempts) == (1, 5)
    assert child.actions == ("copy-0", "plus2", "plus2")
    assert "plus2" not in child.word.body
    assert Probe()(child.word.body, [(Int(17),)]) == [Int(21)]
    cold = teach(*args, limits=(2, 5), count=False, reuse=False)[0]
    assert cold.attempts == 5 and cold.word is cold.level is None


def test_counting_changes_search_even_without_new_calls():
    words = {w.name: w for w in vocabulary()}
    base = [words[k] for k in ("dec", "neg", "abs", "sq", "inc")]
    panels = [lesson("one", lambda x: x + 1), lesson("two", lambda x: x + 2)]
    fixed = teach(base, panels, limits=(5, 11), count=False, reuse=False)
    counted = teach(base, panels, limits=(5, 11), reuse=False)
    assert fixed[0] == counted[0] and fixed[0].level == 0
    assert fixed[1].word is None
    assert counted[1].level == 1 and counted[1].actions == ("copy-0", "inc", "inc")


def test_stop_after_the_last_allowed_example(monkeypatch):
    # Model a proposal agreeing exactly on its prefix, even across a round boundary.
    caps = []

    def solve(_, xs, ys, *, attempts):
        caps.append(attempts)
        return {"termination": "found", "program": (), "actions": (), "attempts": 1}

    def replay(_, body, stacks):
        return [Int(0) if i < len(caps) else None for i in range(len(stacks))]

    monkeypatch.setattr(course.Solver, "solve", solve)
    monkeypatch.setattr(course.Probe, "__call__", replay)
    (row,) = teach([INC], [lesson("zero", lambda _: 0, range(14))], limits=(2, 15, 20))
    assert row.reason == "failed-tests" and row.shown == tuple(range(12))
    assert row.attempts == 12 and caps == [2, 1, *range(13, 3, -1)]


def test_failed_replay_and_search_failure_are_not_learned(monkeypatch):
    questions = [lesson("plus1", lambda x: x + 1)]
    reply = {"termination": "found", "program": ("drop",), "actions": (), "attempts": 1}
    monkeypatch.setattr(course.Solver, "solve", lambda *a, **kw: reply)
    (row,) = teach([INC], questions, limits=(2, 5))
    assert row.reason == "failed-replay" and row.attempts == 1 and row.word is None
    reply.update(termination="timeout", program=None)
    with pytest.raises(RuntimeError, match="timeout"):
        teach([INC], questions, limits=(2,))


def test_course_validation():
    empty = Lesson("empty", "i", ())
    with pytest.raises(ValueError, match="limits"):
        teach([INC], [empty], limits=(1, 4, 3))
    with pytest.raises(ValueError, match="copy-"):
        teach([INC], [Lesson("copy-0", "i", ())])
    for sig in ("l", "ii", "x"):
        with pytest.raises(ValueError):
            teach([INC], [Lesson("bad", sig, (((Int(2),), Int(3)),))])
    good = Lesson("top", "li", (((Lst(()), Int(9)), Int(9)),))
    (row,) = teach([INC], [good], limits=(2,))
    assert row.word.args == "li" and row.shown == (0,)
