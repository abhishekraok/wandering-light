from itertools import product
from operator import neg

import pytest

from experiments.function_tests import DemandLearner, FunctionLearner, infer


def up(x):
    return x + 1


def down(x):
    return x - 1


def test_noisy_checks_can_recover_shared_functions():
    menus = {"f": [down, up], "g": [up, neg]}
    checks = [
        lambda call: call("f", 2) == 3,
        lambda call: call("f", 5) == 6,
        lambda call: call("f", 5) == 4,
        lambda call: call("g", call("f", 4)) == -5,
    ]
    assert infer(menus, checks, passes=1).functions == {"f": up, "g": up}
    result = infer(menus, iter(checks))
    assert result.stable and result.functions == {"f": up, "g": neg}


def test_alternative_can_make_an_unread_name_relevant():
    # Initially the nested check reads f only. Changing g can make
    # replacing f profitable even while the current branch ignores g.
    menus = {"f": [down, up], "g": [down, up]}
    result = infer(
        menus,
        [
            lambda call: call("f", 0) > 0 and call("g", 5) == 6,
            lambda call: call("g", 0) == 1,
        ],
    )
    assert result.functions == {"f": up, "g": up}
    assert result.stable


def test_unchanged_evidence_is_reused_and_repeated_names_change_together():
    def check(call):
        return call("a", 1) == call("a", 1)

    keep = infer({"a": [up, down], "b": [up, down]}, [check, lambda c: c("b", 0) == -1])
    assert keep.stable and keep.functions == {"a": up, "b": down}
    assert keep.applications == 6
    no = infer({"a": [up, down]}, [lambda c: c("a", c("a", 1)) == 1])
    assert no.stable and no.functions == {"a": up}


def test_updates_can_cycle_and_ties_keep_incumbent():
    menus = {"a": [up, down], "b": [up, down]}
    result = infer(menus, [lambda c: c("a", 5) != c("b", 5)])
    assert not result.stable and result.passes == 2
    assert result.functions == {"a": up, "b": up}
    assert infer({"a": [neg, up, down]}, [lambda c: c("a", 2) > 0]).functions["a"] == up


def test_refusal_aborts_check_and_errors_propagate():
    def reject(x):
        return NotImplemented

    model = infer({"a": [reject, up]}, [lambda c: c("a", 0) == 1])
    assert model.stable and model.functions == {"a": up}
    with pytest.raises(ZeroDivisionError):
        infer({"a": [up, lambda x: 5 / x]}, [lambda c: c("a", 0)])
    with pytest.raises(ValueError):
        infer({"f": []}, [])
    with pytest.raises(ValueError):
        infer({}, [], passes=0)


def test_scores_match_independent_replay_for_branching_checks():
    funcs = [neg, down, up]
    menus = {"a": funcs, "b": funcs, "c": funcs}
    tests = [
        lambda c: c("a", 0) < 0 or c("b", c("a", 1)) == 0,
        lambda c: c("c", 2) > 1 and c("a", 1) == 2,
        lambda c: c("b", c("b", -1)) == 1,
        lambda c: c("c" if c("a", 0) else "b", 2) == 1,
    ]

    def score(d, answers):
        return sum(
            test(lambda name, x: d[name](x)) == y
            for test, y in zip(tests, answers, strict=True)
        )

    for answers in product([False, True], repeat=4):
        checks = [
            lambda c, t=t, y=y: t(c) == y for t, y in zip(tests, answers, strict=True)
        ]
        d = dict.fromkeys(menus, neg)
        seen = {tuple(d.values())}
        for step in range(1, 9):
            original = score(d, answers)
            updated = d.copy()
            for k in d:
                best = max(funcs, key=lambda f: score(d | {k: f}, answers))
                if score(d | {k: best}, answers) > original:
                    updated[k] = best
            assert infer(menus, checks, passes=step).functions == updated
            d = updated
            if tuple(d.values()) in seen:
                break
            seen.add(tuple(d.values()))


def test_a_lead_survives_discarding_tests_until_enough_evidence_arrives():
    def positive(call):
        return call("f", 0) == 1

    def negative(call):
        return call("f", 0) == -1

    learner = FunctionLearner({"f": [down, up]})
    first = learner.update([positive, positive], passes=1)
    assert first.functions == {"f": up} and not first.stable
    assert first.applications == 8  # Includes refreshing after the final change.
    assert not learner.retained
    first.functions.clear()
    assert learner.update(iter([negative, negative])).functions == {"f": up}
    assert learner.update([negative]).functions == {"f": down}


def test_replay_never_counts_a_test_twice():
    def positive(call):
        return call("f", 0) == 1

    def negative(call):
        return call("f", 0) == -1

    learner = FunctionLearner({"f": [up, down]}, replay=1)
    learner.update([positive])
    assert learner.retained == (positive,)
    assert learner.update([]).applications == 2
    assert learner.update([negative, negative]).functions == {"f": down}
    assert len(learner.retained) == 1


def test_replay_can_keep_a_branch_seen_only_under_a_replacement():
    def joint(call):
        return call("f", 0) > 0 and call(1, 5) == 6

    menus = {"f": [down, up], 1: [down, up], "fixed": [neg]}
    learner = FunctionLearner(menus, replay=1)
    assert learner.update([lambda c: c("fixed", 1) == -1, joint]).stable
    assert learner.retained == (joint,)
    second = learner.update([lambda c: c(1, 0) == 1])
    assert second.stable and second.functions == {"f": up, 1: up, "fixed": neg}


def test_replay_without_evictions_matches_cumulative_training_when_votes_agree():
    menus = {"a": [down, up], "b": [down, up]}
    tests = [
        lambda c: c("a", 0) > 0,
        lambda c: c("a", c("b", 0)) == 2,
        lambda c: c("b", 1) > 1,
    ]
    learner = FunctionLearner(menus, replay=len(tests))
    for i, check in enumerate(tests, start=1):
        result = learner.update([check])
        assert result.stable and result.functions == infer(menus, tests[:i]).functions
        assert learner.retained == tuple(tests[:i])
    with pytest.raises(ValueError):
        FunctionLearner(menus, replay=-1)
    with pytest.raises(ValueError):
        learner.update([], passes=0)


def test_pair_updates_keep_common_code_until_the_tests_demand_a_split():
    candidates = {"a": [down, up], "b": [down, up]}
    tests = [lambda c: c("a", 0) == 1, lambda c: c("a", 3) == 4]
    pairs = [("a", "b")]
    assert infer(candidates, tests, pairs=iter(pairs)).functions == {"a": up, "b": up}
    tests.append(lambda c: c("b", 0) == -1)
    assert infer(candidates, tests, pairs=pairs).functions == {"a": up, "b": down}
    assert infer(candidates, tests, pairs=pairs, split_cost=1).functions == {
        "a": up,
        "b": up,
    }
    with pytest.raises(ValueError, match="disjoint"):
        infer(candidates, tests, pairs=[("a", "b"), ("b", "a")])
    with pytest.raises(ValueError, match="known"):
        infer(candidates, tests, pairs=[("a", "missing")])
    with pytest.raises(ValueError, match="finite"):
        infer(candidates, tests, pairs=pairs, split_cost=float("nan"))


def test_changes_revisit_branches_reachable_only_by_a_pair():
    tests = [
        lambda call: call("a", 0) > 0 and call("b", 0) > 0 and call("c", 0) > 0,
        lambda call: call("c", 2) == 3,
    ]
    menus = dict.fromkeys("abc", (down, up))
    assert infer(menus, tests).functions == {"a": down, "b": down, "c": up}
    result = infer(menus, tests, pairs=[("a", "b")])
    assert result.stable and result.functions == dict.fromkeys("abc", up)


@pytest.mark.parametrize("penalty", [0, 0.5, 1, 2])
def test_overlapping_reads_match_exhaustive_local_search(penalty):
    menus = {"a": [neg, down, up], "b": [down, up, neg], "c": [down, up]}
    tests = [
        lambda call: call("a", call("b", 1)) == 2,
        lambda call: call("a", 0) > 0 and call("b", 2) == 3,
        lambda call: call("b", 0) == -1 or call("c", 0) > 0,
        lambda call: call("b", call("a", call("c", 1))) < 0,
        lambda call: call("a" if call("c", 0) > 0 else "b", 1) < 1,
    ]
    for answers in product([False, True], repeat=len(tests)):
        checks = [
            lambda c, t=t, y=y: t(c) == y for t, y in zip(tests, answers, strict=True)
        ]

        def score(pair, c, checks=checks):
            a, b = pair
            funcs = {"a": a, "b": b, "c": c}
            return sum(t(lambda name, x: funcs[name](x)) for t in checks) - penalty * (
                a != b
            )

        old = {k: v[0] for k, v in menus.items()}
        seen = {tuple(old.values())}
        for step in range(1, 9):
            c = old["c"]
            pair = (old["a"], old["b"])
            val = score(pair, c)
            best = max(
                product(menus["a"], menus["b"]),
                key=lambda p: (score(p, c), p[0] == p[1]),
            )
            other = max(menus["c"], key=lambda f: score(pair, f))
            if score(best, c) > val:
                old["a"], old["b"] = best
            if score(pair, other) > val:
                old["c"] = other
            actual = infer(
                menus, checks, pairs=[("a", "b")], split_cost=penalty, passes=step
            )
            assert actual.functions == old
            state = tuple(old.values())
            if state in seen:
                break
            seen.add(state)


def test_disjoint_checks_only_try_individual_candidates():
    calls = []

    def positive(name):
        def check(call):
            calls.append(name)
            return call(name, 0) > 0

        return check

    menus = {"x": [down, neg, up], "y": [neg, up]}
    result = infer(menus, [positive("x"), positive("y")], pairs=[("x", "y")], passes=1)
    assert result.functions == dict.fromkeys("xy", up)
    assert result.applications == len(calls) == 5


def test_demand_unlocks_a_caller_and_keeps_its_cached_inputs():
    tests = [
        (("f", "g"), lambda c: c("g", c("f", 4)) == -5),
        (("f",), lambda c: c("f", 2) == 3),
    ]
    learner = DemandLearner({"f": [up, down], "g": [up, neg]}, tests)
    assert learner.update({"g": 1}, 2) == 2
    snapshot = learner.functions
    assert snapshot == {"f": up}
    assert learner.update({"g": 1}, 5) == 3
    assert learner.functions == {"f": up, "g": neg}
    assert learner.remaining == 2
    snapshot.clear()
    assert learner.functions["f"] is up


def test_demand_divides_by_length_and_menu_size():
    tests = [
        (("a", "a"), lambda c: c("a", c("a", 0)) == 2),
        (("b",), lambda c: c("b", 1) == 2),
        (("c",), lambda c: c("c", 2) == -2),
    ]
    menus = {"a": [up, down], "b": [up, neg, down], "c": [up, neg]}
    learner = DemandLearner(menus, tests)
    assert learner.update({"a": 3, "b": 2, "c": 2}, 2) == 2
    assert learner.functions == {"c": neg}
    assert learner.update({"a": 4, "b": 3}, 4) == 4
    assert learner.functions == {"a": up, "c": neg}


def test_demand_stops_before_overspending_and_discards_partial_votes():
    events = []

    def refused(x):
        events.append(x)
        return NotImplemented

    def noisy(x):
        events.append(x)
        return x

    tests = [
        (("k",), lambda c: c("k", 1) == 1),
        (("k",), lambda c: c("k", 2) == 3),
    ]
    learner = DemandLearner({"k": [noisy, refused, up]}, tests)
    assert learner.update({}, 0) == 0 and events == []
    assert learner.update({}, 1) == 1 and events == [1]
    assert learner.functions == {}
    assert learner.update({}, 3) == 3 and events == [1, 2, 2]
    assert learner.functions == {"k": up}


def test_demand_waits_for_a_unique_leader_then_never_revises():
    tests = [
        (("a",), lambda c: c("a", 0) <= 1),
        (("a",), lambda c: c("a", 2) == 3),
        (("a",), lambda c: c("a", 2) == 1),
        (("a",), lambda c: c("a", 2) == 1),
    ]
    learner = DemandLearner({"a": [up, down], "b": [neg, neg]}, tests)
    assert learner.update({}, 2) == 2
    assert learner.functions == {"b": neg}
    assert learner.update({}, 10) == 2
    assert learner.functions == {"b": neg, "a": up}


def test_demand_requires_declared_test_names_and_valid_budgets():
    menus = {"a": [up, down], "b": [up, neg]}
    with pytest.raises(ValueError, match="unknown"):
        DemandLearner(menus, [(("z",), lambda c: True)])
    learner = DemandLearner(menus, [(("a",), lambda c: c("b", 1) == 2)])
    for k in (-1, 1.5, True):
        with pytest.raises(ValueError, match="budget"):
            learner.update({}, k)
    for q in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="demand"):
            learner.update({"a": q}, 5)
    with pytest.raises(ValueError, match="undeclared"):
        learner.update({}, 1)


def test_demand_accumulates_partial_evidence_and_skips_blocked_tests():
    tests = [
        (("x", "y"), lambda c: c("y", c("x", 2)) == 5),
        (("z",), lambda c: c("z", 3) > 0),
        (("z",), lambda c: c("z", 3) < 3),
    ]
    learner = DemandLearner({k: [up, down, neg] for k in "xyz"}, tests)
    assert learner.update({"z": 1}, 3) == 3
    assert learner.functions == {}
    assert learner.update({"x": 1}, 5) == 3
    assert learner.functions == {"z": down}
    assert learner.remaining == 2


def test_confirmation_waits_and_prices_just_the_leaders():
    menus = {"f": [up, down, neg], "g": [down, up]}
    tests = [
        (("f",), lambda c: c("f", 2) == 3),
        (("g",), lambda c: c("g", 0) == -1),
        (("f",), lambda c: c("f", 3) == 4),
    ]
    model = DemandLearner(menus, tests, confirm=True)
    assert model.update({"f": 1}, 3) == 3 and not model.functions
    # f wins because its second test needs only a single call.
    assert model.update({"f": 2, "g": 3}, 1) == 1
    assert model.functions == {"f": up}
    assert model.update({}, 20) == 2 and model.remaining == 18
    assert model.functions == {"f": up}


def test_confirmation_reopens_an_alternative_and_shares_calls_on_failure():
    tests = [
        (("f",), lambda c: c("f", 1) == 2),
        (("x", "f"), lambda c: c("f", c("x", -4)) == 3),
        (("x", "f"), lambda c: c("f", c("x", -5)) == 4),
    ]
    model = DemandLearner({"x": [neg], "f": [up, down, neg]}, tests, confirm=True)
    assert model.update({}, 3) == 3
    # The previous leader fails. Reuse x across both rounds. Now tied.
    assert model.update({}, 4) == 4 and model.functions == {"x": neg}
    assert model.update({}, 3) == 3 and model.functions == {"x": neg, "f": down}


def test_confirmation_does_not_count_interrupted_votes_or_duplicate_a_winner():
    def partial(x):
        return x + 1 if x == 0 else NotImplemented

    tests = [
        (("f",), lambda c: c("f", 0) == 1),
        (("f",), lambda c: c("f", 1) == 0),
        (("f",), lambda c: c("f", 2) == 1),
    ]
    model = DemandLearner({"f": [partial, down, neg]}, tests, confirm=True)
    assert model.update({}, 3) == 3
    # Interrupted after a passing alternative. The last test can only tie.
    assert model.update({}, 2) == 2 and not model.functions
    assert model.update({}, 8) == 3 and not model.functions
    assert model.remaining == 5


def test_confirmation_uses_an_independent_check_before_unlocking_a_caller():
    tests = [
        (("a",), lambda c: c("a", 1) == 2),
        (("a",), lambda c: c("a", 2) == 3),
        (("a", "b"), lambda c: c("b", c("a", 3)) == -4),
        (("a", "b"), lambda c: c("b", c("a", 4)) == -5),
    ]
    model = DemandLearner({"a": [up, down], "b": [up, neg]}, tests, confirm=True)
    assert model.update({"b": 1}, 6) == 6
    assert model.functions == {"a": up}
    assert model.update({}, 2) == 2
    assert model.functions == {"a": up, "b": neg}


@pytest.mark.parametrize("confirm", [False, True])
def test_leaders_snapshot_distinguishes_ties_from_committed_choices(confirm):
    menus = {"a": [down, up, neg], "b": [up], "c": [down, up]}
    tests = [
        (("a",), lambda c: c("a", 3) > 0),
        (("a",), lambda c: c("a", 1) == 2),
    ]
    learner = DemandLearner(menus, tests, confirm=confirm)
    assert learner.leaders == {"b": (up,)}
    assert learner.update({}, 3) == 3
    old = learner.leaders
    assert old == {"b": (up,), "a": (down, up)}
    assert learner.functions == {"b": up}
    assert learner.update({}, 3) == (2 if confirm else 3)
    assert learner.leaders == {"b": (up,), "a": (up,)}
    assert learner.functions == {"b": up, "a": up}
    assert old["a"] == (down, up)
    learner.leaders.clear()
    assert learner.leaders["a"] == (up,)


def test_tentative_leader_can_be_used_without_unlocking_another_test():
    tests = [
        (("f",), lambda c: c("f", 2) == 3),
        (("f", "g"), lambda c: c("g", c("f", 2)) == 2),
    ]
    model = DemandLearner({"f": [up, neg], "g": [down, up]}, tests, confirm=True)
    assert model.update({"g": 1}, 9) == 2
    assert model.leaders == {"f": (up,)}
    assert not model.functions and model.remaining == 7
