from itertools import product
from operator import and_, neg, pos, xor

import pytest

from experiments.shared_choices import Call, Choices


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
