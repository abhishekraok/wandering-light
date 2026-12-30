from itertools import product
from math import factorial, prod
from operator import add, and_, mul, neg, pos, sub, xor

import pytest

from experiments.shared_choices import Call, Choices, lesson_order


def up(x):
    return x + 1


def down(x):
    return x - 1


def yes():
    return True


def no():
    return False


def test_new_answer_resolves_an_old_call():
    model = Choices({"a": [up, down], "b": [up, down]})
    assert model.observe(Call("b", Call("a", 5)), 5) == 6
    assert not model.resolved()
    assert model._uses["a"]
    model.observe(Call("a", 3), 4)
    assert model.resolved() == {"a": up, "b": down}
    assert not model._uses["b"]
    assert model.observe(Call("b", Call("a", 10)), 10) == 2


def test_ambiguous_lessons_intersect_and_release_unresolved_callers():
    model = Choices({"f": [neg, pos, abs]})
    model.observe(Call("f", -3), 3)
    assert model.options("f") == {abs, neg}
    assert not model._uses["f"]
    model.observe(Call("f", 1), 1)
    assert model.resolved()["f"](-4) == 4


def test_one_value_keeps_exponentially_many_derivations():
    model = Choices({"edit": [str.upper, str.lower]})
    x = "!"
    for _ in range(80):
        x = Call("edit", x)
    assert model.observe(x, "!", limit=160) == 160
    assert not model._uses["edit"]
    assert model.options("edit") == {str.upper, str.lower}


def test_no_partial_update_on_limit_or_conflict_in_an_older_caller():
    model = Choices(
        {"p": [yes, no], "q": [yes, no], "different": [xor], "both": [and_]}
    )
    model.observe(Call("different", Call("p"), Call("q")), True)
    with pytest.raises(TimeoutError):
        model.observe(Call("q"), True, limit=1)
    with pytest.raises(ValueError):
        model.observe(Call("both", Call("p"), Call("q")), True)
    assert model.options("p") == model.options("q") == {yes, no}
    model.observe(Call("q"), True)
    assert model.resolved()["p"] is no
    with pytest.raises(ValueError):
        model.observe(Call("p"), True)
    assert model.resolved()["p"] is no


def test_repeated_use_intersects_sites_and_does_not_promise_global_consistency():
    model = Choices({"p": [yes, no], "pair": [lambda a, b: (a, b)], "different": [xor]})
    with pytest.raises(ValueError):
        model.observe(Call("pair", Call("p"), Call("p")), (True, False))
    # Either site can use either option with the other set oppositely.
    model.observe(Call("different", Call("p"), Call("p")), True)
    assert model.options("p") == {yes, no}


def test_partial_function_and_failed_calls_are_counted():
    def first(xs):
        return xs[0] if xs else NotImplemented

    def size(xs):
        return len(xs)

    model = Choices({"read": [first, size, first]})
    assert model.observe(Call("read", ()), 0) == 2
    assert model.options("read") == {size}
    with pytest.raises(ValueError):
        Choices({"read": []})
    with pytest.raises(TypeError):
        model.observe(1, 1)


def test_choices_cover_all_joint_explanations_at_every_prefix():
    options = [up, down, neg, abs]
    keys = ["f", "g", "h"]

    def combine(a, b, c):
        return a - b + c

    # Three inputs, nested calls, repeated names, and several callers.
    model = Choices({**dict.fromkeys(keys, options), "combine": [combine]})
    survivors = list(product(options, repeat=3))

    def run(f, g, h, x):
        return combine(f(g(x)), h(-x), g(x))

    for x in [0, -1, 2, 4, -5]:
        answer = run(down, abs, neg, x)
        model.observe(
            Call("combine", Call("f", Call("g", x)), Call("h", -x), Call("g", x)),
            answer,
        )
        survivors = [m for m in survivors if run(*m, x) == answer]
        assert survivors
        for i, name in enumerate(keys):
            assert {m[i] for m in survivors} <= model.options(name)


def test_new_caller_resolves_old_choices_without_any_direct_observations():
    def double(x):
        return 2 * x

    model = Choices(
        {
            "shared": [down, up, neg],
            "left": [down, up, double],
            "right": [down, up, double],
        }
    )
    model.observe(Call("left", Call("shared", 1)), 0)
    assert model.options("left") == {double, up}
    assert not model.resolved()
    model.observe(Call("right", Call("shared", 4)), 6)
    assert model.resolved() == {"shared": down, "left": double, "right": double}
    assert not any(model._uses.values())


def test_profile_needs_an_old_constraint_even_with_as_many_trees_as_assignments():
    model = Choices({"a": [up, down], "b": [up, down]})
    # Four possible assignments, four derivations, but only two distinct
    # assignments supported. Either call could produce the final answer.
    model.observe_profile([("a", 1), ("b", 1)], [5], 5)
    assert not model.resolved()
    model.observe(Call("a", 3), 4)
    assert model.resolved() == {"a": up, "b": down}
    assert not any(model._uses.values())


def test_profile_handles_constructed_literals_repeated_names_and_repeated_reads():
    model = Choices({"c": [yes, no], "op": [and_, xor]})
    model.observe_profile([("c", 0), ("op", 2), ("c", 0)], [], True)
    # Either implementation could work under the repeated-name relaxation.
    assert not model.resolved()
    model.observe_profile([("c", 0)], [], True)
    assert model.resolved() == {"c": yes, "op": and_}

    model = Choices({"combine": [add, mul, sub]})
    assert model.observe_profile([("combine", 2)], [3, 5, 3], 9) == 12
    assert model.resolved() == {"combine": mul}


def test_profile_budget_and_failed_applications_are_atomic():
    def first(x):
        return x[0] if x else NotImplemented

    model = Choices({"read": [first, len]})
    with pytest.raises(TimeoutError):
        model.observe_profile([("read", 1)], [()], 0, limit=1)
    with pytest.raises(ValueError):
        model.observe_profile([("read", 1)], [()], 1)
    assert model.options("read") == {first, len}
    assert model.observe_profile([("read", 1)], [()], 0, limit=2) == 2
    assert model.resolved() == {"read": len}
    for malformed in ([], [("read", -1)], [("read", 1.5)]):
        with pytest.raises(ValueError):
            model.observe_profile(malformed, [()], 0)


def test_profiles_keep_every_assignment_that_explains_some_wiring():
    # An independent enumeration of the two possible unary orders and
    # every way to place the binary call. All supplied inputs can be reused.
    def answers(f, g, h, xs):
        for x, y in product(xs, repeat=2):
            for u, v in [(f, g), (g, f)]:
                yield h(u(v(x)), y)
                yield h(x, u(v(y)))
                yield h(u(x), v(y))
                yield u(h(v(x), y))
                yield u(h(x, v(y)))
                yield u(v(h(x, y)))

    options = {"f": [up, down, neg], "g": [abs, up, down], "h": [sub, mul]}
    model = Choices(options)
    possible = list(product(*options.values()))
    profile = [("f", 1), ("g", 1), ("h", 2)]
    for xs in [(0, 1), (-3,), (3, 4), (-7,), (2,)]:
        answer = down(sub(abs(xs[0]), xs[-1]))
        model.observe_profile(profile, xs, answer)
        possible = [p for p in possible if answer in answers(*p, xs)]
        assert possible
        for j, name in enumerate(options):
            assert {p[j] for p in possible} <= model.options(name)
        profile.reverse()
    assert model.resolved()


def test_counts_revisit_a_profile_with_unknown_arities():
    arities = {up: 1, mul: 2}
    model = Choices({"a": arities, "b": arities})
    model.observe_counts({"a": 1, "b": 1}, [3], 10, arities=arities)
    assert not model.resolved()
    model.observe_counts({"a": 2}, [3], 5, arities=arities)
    assert model.resolved() == {"a": up, "b": mul}
    assert not any(model._uses.values())


def test_counts_admit_all_two_call_trees_with_mixed_arities():
    def zero():
        return 0

    arities = {zero: 0, neg: 1, up: 1, sub: 2}
    xs = [2, 5]

    def answers(outer, inner):
        for args in product(xs, repeat=arities[inner]):
            child = inner(*args)
            if arities[outer] == 1:
                yield outer(child)
            if arities[outer] == 2:
                for x in xs:
                    yield outer(child, x)
                    yield outer(x, child)

    expected = {}
    for f, g in product(arities, repeat=2):
        for y in answers(f, g):
            expected.setdefault(y, set()).update((f, g))
    for y, choices in expected.items():
        model = Choices({"a": arities, "b": arities})
        model.observe_counts({"b": 1, "a": 1}, xs, y, arities=arities)
        assert model.options("a") == model.options("b") == choices


def test_count_limits_and_invalid_profiles_leave_choices_unchanged():
    arities = {yes: 0, neg: 1, mul: 2}
    model = Choices({"f": arities})
    for bad in ({}, {"f": 0}, {"f": -1}, {"f": True}, {"f": 1.5}):
        with pytest.raises(ValueError):
            model.observe_counts(bad, [4], 16, arities=arities)
    with pytest.raises(ValueError):
        model.observe_counts({"f": 1}, [4], 16, arities={**arities, mul: -1})
    with pytest.raises(TimeoutError):
        model.observe_counts({"f": 1}, [4], 16, arities=arities, limit=2)
    with pytest.raises(ValueError):
        model.observe_counts({"f": 1}, [4], 5, arities=arities)
    assert model.options("f") == arities.keys()
    assert model.observe_counts({"f": 1}, [], True, arities=arities) == 1
    assert model.resolved() == {"f": yes}


def test_order_updates_after_a_lesson_and_skips_known_profiles():
    arities = {up: 1, mul: 2}
    learner = Choices({"a": arities, "b": arities})
    profiles = [{"a": 1, "b": 1}, {"b": 2}, {"a": 1}]
    answers = [10, 27, 4]
    used = []
    for j in lesson_order(profiles, learner.options):
        learner.observe_counts(profiles[j], [3], answers[j], arities=arities)
        used.append(j)
    assert used == [2, 0]
    assert learner.resolved() == {"a": up, "b": mul}


@pytest.mark.parametrize("arity", [1, 2, 3])
def test_order_matches_rescoring_pending_lessons_even_for_nonlocal_changes(arity):
    profiles = [{"b": 2}, {"a": 2}, {"a": 1, "b": 1}] + [
        {"a": a, "b": b, "c": c} for a, b, c in product(range(1, 4), repeat=3)
    ]
    sizes = {"a": 16, "b": 5, "c": 8}

    widths = [1 + j % 4 for j in range(len(profiles))]

    def rank(j):
        counts = profiles[j]
        calls = sum(counts.values())
        ways = prod(sizes[k] ** n for k, n in counts.items())
        return factorial(calls) * ways * widths[j] ** (1 + calls * (arity - 1))

    pending = list(range(len(profiles)))
    order = lesson_order(
        profiles, lambda k: range(sizes[k]), input_counts=iter(widths), max_arity=arity
    )
    for i, j in enumerate(order):
        pending = [k for k in pending if any(sizes[x] > 1 for x in profiles[k])]
        assert j == min(pending, key=rank)
        pending.remove(j)
        if i == 0:
            sizes["c"] = 1
        if i == 2:
            sizes["a"] = 2
            sizes["b"] = 1
    assert not pending
    assert not list(lesson_order([], sizes.get))
    with pytest.raises(ValueError):
        list(lesson_order([{"a": 0}], sizes.get))


def test_width_can_outweigh_a_smaller_menu_but_known_names_stay_skipped():
    menus = {"x": range(2), "y": range(5), "z": range(1)}
    profiles = [{"x": 1}, {"y": 1}, {"z": 1}]
    widths = [2, 1, 3]
    assert list(lesson_order(profiles, menus.get)) == [0, 1]
    assert list(lesson_order(profiles, menus.get, input_counts=widths)) == [1, 0]
    order = lesson_order(profiles, menus.get, input_counts=widths, max_arity=1)
    assert list(order) == [0, 1]
    order = lesson_order(profiles, menus.get, input_counts=[0, 0, 0], max_arity=0)
    assert list(order) == [0, 1]


def test_reject_invalid_input_widths_before_teaching_any_lessons():
    profiles = [{"a": 1}, {"b": 1}]
    options = {"a": [up, mul], "b": [up, mul]}.get
    for widths in ([1], [1, 2, 3], [0, -1], [1, 0.5], [1, False]):
        with pytest.raises(ValueError):
            next(lesson_order(profiles, options, input_counts=widths))
    with pytest.raises(ValueError):
        next(lesson_order(profiles, options, max_arity=-1))
