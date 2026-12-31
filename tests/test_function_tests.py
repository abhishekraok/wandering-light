from itertools import product
from operator import neg

import pytest

from experiments.function_tests import FunctionLearner, infer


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
