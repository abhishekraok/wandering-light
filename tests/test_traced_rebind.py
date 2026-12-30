import pytest

from experiments.diagnostic_queries import Match
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.rebind import observe
from experiments.traced_fragments.words import Word, vocabulary
from wandering_light.stack_machine import Int, Lst

WORDS = {w.name: w for w in vocabulary()}


def test_recover_old_order_and_compile_after_identifying_swapped_operands():
    old = [WORDS["sub"], WORDS["0"], WORDS["1"]]
    catalog = observe(old)
    bodies = {4: ("1",), 9: ("swap", "sub"), 2: ("0",)}
    probe = Probe()
    calls = []
    compiled = []

    def query(handle, xs):
        assert not compiled
        calls.append(handle)
        return probe(bodies[handle], [xs])[0]

    def compile_call(handle):
        compiled.append(handle)
        return bodies[handle]

    bound = catalog.bind({4: "", 9: "ii", 2: ""}, query, compile_call)
    assert compiled == [9, 2, 4]
    assert bound.bindings == {"sub": (9, True), "1": (4, False), "0": (2, False)}
    assert bound.words[1:] == old[1:]
    assert bound.words[0].body == ("swap", "swap", "sub")
    assert probe(bound.words[0].body, [(Int(7), Int(4))]) == [Int(3)]
    for h, m in bound.matches.items():
        assert calls.count(h) == len(m.asked) > 0


def test_reversed_mixed_signature_and_missing_handles():
    word = Word("push", "li", 10, ("cons",), False)
    catalog = observe([word])
    body = ("swap", "cons")
    probe = Probe()
    found = catalog.bind(
        {0: "ii", 1: "il"},
        lambda h, xs: probe(body, [xs])[0],
        lambda h: body,
    )
    assert found.matches[0] == Match((), ())
    assert found.bindings == {"push": (1, True)}
    assert probe(found.words[0].body, [(Lst(()), Int(4))]) == [Lst((Int(4),))]


def test_bindings_respect_ties_and_keep_first_handle():
    word = WORDS["neg"]
    alias = word._replace(name="alias")
    catalog = observe([word, alias])
    handles = {8: "i", 2: "i"}

    def query(handle, xs):
        return Int(-xs[0].value)

    bound = catalog.bind(handles, query, lambda h: word.body, checks=0)
    assert bound.matches[8] == Match((("neg", False), ("alias", False)), ())
    assert bound.words == [word]
    both = catalog.bind(handles, query, lambda h: word.body, aliases=True)
    assert both.bindings == {"neg": (8, False), "alias": (8, False)}
    assert both.words == [word, alias]
    with pytest.raises(ValueError, match="distinct"):
        observe([word, word])


def test_challenges_reject_failures_and_unknown_results():
    catalog = observe([WORDS["0"]])
    for answer in (None, Int(42)):
        found = catalog.bind(
            {1: ""},
            lambda h, xs, y=answer: y,
            lambda h: pytest.fail("unknown operation compiled"),
        )
        assert found.matches == {1: Match((), (0,))}
        assert not found.words and not found.bindings
