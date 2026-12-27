import pytest

from experiments.traced_fragments.callers import CallSite, RepairMemory
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.search import N_EFFECTS, SearchMemory, Solver
from experiments.traced_fragments.words import Word
from wandering_light.macro_actions import expand_program
from wandering_light.stack_machine import Int, parse_stack
from wandering_light.stack_pbe import BASIS, run_program

SQ = Word("square", "i", 1, ("dup", "mul"), False)
NEG = Word("neg", "i", 1, ("0", "swap", "sub"), False)


def test_one_body_for_different_callers_and_stack_heights():
    before, after = ["dup"], ["add"]
    first = CallSite(args="i", before=before, after=after)
    before.clear()
    after.clear()
    assert first.before == ("dup",) and first.after == ("add",)
    assert first.fill(("1", "add")) == ("dup", "1", "add", "add")
    second = CallSite("i", before=("swap",), after=("sub",))
    # 1 + f(1) = 2 allows identity. The second caller needs 30 - f(3) = 21.
    inputs, outputs = ("1", "3 30"), ("2", "21")
    sites = [first, second]
    row = Solver([SQ]).solve(inputs, outputs, attempts=8, callers=sites)
    assert row["actions"] == ("copy-0", "square")
    assert Probe()(row["program"], [(Int(3),)]) == [Int(9)]
    for site, given, wanted in zip(sites, inputs, outputs, strict=True):
        stack = parse_stack(given, basis=BASIS)
        actual, _ = run_program(site.fill(row["program"]), stack)
        assert actual == parse_stack(wanted, basis=BASIS)


def test_list_below_an_integer_and_a_suffix_that_fails_on_an_intermediate():
    # An integer read alone cannot run uncons, but it can still feed cons.
    site = CallSite("li", before=("swap",), after=("uncons", "drop"))
    cons = Word("cons", "li", 1, ("cons",), False)
    row = Solver([cons]).solve(
        ("7 (3 4)", "9 (5)"), ("(3 4)", "(5)"), attempts=8, callers=[site, site]
    )
    assert row["actions"] == ("copy-1", "copy-0", "cons")
    stack = parse_stack("(8 1) 6", basis=BASIS)
    assert run_program(row["program"], stack)[0] == parse_stack("(6 8 1)", basis=BASIS)


def test_multiple_fits_keep_distinct_returns_with_the_same_observed_square():
    site = CallSite("i", after=("dup", "mul"))
    row = Solver([NEG]).solve(("3",), ("9",), callers=[site], fits=2, attempts=8)
    first, second = row["candidates"]
    assert row["program"] == first["program"]
    probe = Probe()
    for candidate, value in [(first, 3), (second, -3)]:
        assert probe(candidate["program"], [(Int(3),)]) == [Int(value)]
        assert probe(site.fill(candidate["program"]), [(Int(3),)]) == [Int(9)]


def test_plain_search_does_not_leak_across_a_call():
    solver = Solver([SQ])
    args = ("2",), ("4",)
    plain = solver.solve(*args, attempts=1)
    assert plain["actions"] == ("copy-0", "square")
    site = CallSite("i", after=("1", "add"))
    assert solver.solve(*args, callers=[site], attempts=1)["program"] is None
    assert solver.solve(*args, attempts=1) == plain


def test_fuel_is_shared_across_the_entire_filled_program():
    # Each map takes 15 + 12*n fuel. Both phases fit independently in either case.
    body = ("[", *(("dup", "drop") * 6), "]", "map")
    site = CallSite("l", before=body, after=body)

    def fit(n):
        xs = "(" + " ".join(["1"] * n) + ")"
        return Solver([SQ]).solve((xs,), (xs,), callers=[site], attempts=2)["program"]

    assert fit(83) is not None
    assert fit(85) is None


def test_bad_signatures_counts_and_opcodes():
    solver, xs = Solver([SQ]), ("1", "2")
    good = {"args": "i"}
    for specs in [
        [good],
        [good, {"args": "l"}],
        [good, {"args": ""}],
        [good, {"args": "iii"}],
        [good, {"args": "ib"}],
        [good, {"args": "i", "before": ("unknown",)}],
        [{"args": "i", "after": ("unknown",)}, good],
    ]:
        with pytest.raises(ValueError):
            solver.solve(xs, xs, attempts=1, callers=[CallSite(**s) for s in specs])


def test_invalid_prefix_or_arguments_are_unsupported():
    cases = [("2", CallSite("i", before=("0", "div"))), ("3 (4)", CallSite("li"))]
    for given, site in cases:
        row = Solver([SQ]).solve((given,), ("2",), attempts=8, callers=[site])
        assert row["termination"] == "unsupported" and row["program"] is None


def test_callers_reject_incompatible_search_modes():
    solver = Solver([SQ])
    options = {"attempts": 8, "callers": [CallSite("i")]}
    penalty = {"effect": [0] * (N_EFFECTS + 1)}
    with SearchMemory() as memory:
        modes = [{"joins": 0.5}, {"memory": memory}, {"trace": True}, penalty]
        for extra in modes:
            with pytest.raises(ValueError):
                solver.solve(("2",), ("4",), **options, **extra)
    with pytest.raises(ValueError):
        Solver([SQ], lazy=True).solve(("2",), ("4",), **options)


def test_reuse_only_after_whole_replay_and_latest_success_breaks_ties():
    bank = RepairMemory(Solver([SQ, NEG]))

    identity = CallSite("i")

    def repair(name, y, site=identity):
        return bank.repair(name, site, ["3"], [y], attempts=8)

    a = repair("f", "9")
    assert a.component and not a.reused
    plus = CallSite("i", after=("1", "add"))
    b = repair("f", "10", plus)
    assert b.reused and b.attempts == 0 and b.program == plus.fill(a.component)
    assert not repair("g", "10", plus).reused
    c = repair("f", "-3")
    assert not c.reused and c.component and a.component != c.component
    either = CallSite("i", after=("drop", "1"))
    assert repair("f", "1", either).component == c.component
    assert repair("f", "9").reused
    assert repair("f", "1", either).component == a.component


def test_anonymous_reuse_needs_more_than_the_shortest_example():
    memory = RepairMemory(Solver([SQ, NEG]))
    site = CallSite("i")
    identity = memory.repair(None, site, ["3"], ["3"], attempts=8)
    square = memory.repair(None, site, ["3"], ["9"], attempts=8)
    assert square.component != identity.component
    # Both answers fit the short pair 0 -> 0. Only identity fits the other one.
    result = memory.repair(None, site, ["12", "0"], ["12", "0"], attempts=8)
    assert result.reused and result.component == identity.component
    negative = memory.repair(None, site, ["3"], ["-3"], attempts=8)
    assert negative.program and not negative.reused


def test_predicate_return_can_feed_the_suffix_on_cold_and_cached_calls():
    head = Word("head", "l", 1, tuple(expand_program(["head"])), False)
    bank = RepairMemory(Solver([head]))
    learned = bank.repair("f", CallSite("l"), ["(7)"], ["7"], attempts=1)
    site = CallSite(
        "l", before=("dup", "eq?", "quote"), after=tuple(expand_program(["bool>int"]))
    )
    warm = bank.repair("f", site, ["3"], ["1"], attempts=1)
    cold = bank.repair("g", site, ["3"], ["1"], attempts=1)
    assert warm.reused and not cold.reused
    assert warm.component == cold.component == learned.component
    assert warm.program == cold.program


def test_cached_identity_still_checks_argument_types_and_request_limits():
    bank = RepairMemory(Solver([SQ]))
    site = CallSite("i")
    assert bank.repair("f", site, ["2"], ["2"], attempts=1).component is not None
    # A raw identity would fit on a list even though f is declared on integers.
    bad = bank.repair("f", site, ["(2)"], ["(2)"], attempts=1)
    assert bad.program is None and not bad.reused
    for xs, ys, limit in [([], [], 1), (["2"], [], 1), (["2"], ["2"], 0)]:
        with pytest.raises(ValueError):
            bank.repair("f", site, xs, ys, attempts=limit)
