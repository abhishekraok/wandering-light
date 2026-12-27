import pytest

from experiments.traced_fragments.predictive import identify


def squared(inputs):
    return [sum(seq) ** 2 for seq in inputs]


def test_square_of_sum_requires_more_than_the_current_answer():
    contexts = [(0,), (1,), (-1,), (2,)]
    basis = identify(squared, contexts, [(), *contexts])
    assert basis.prefixes == ((1,), (0,), (-1,))
    assert basis.suffixes == ((), (1,), (-1,))
    assert basis.matrix == ((1, 4, 0), (0, 1, 1), (1, 0, 4))
    alphabet = [0, 1, -1, 2, -2, 2**80 + 1]
    machine = basis.compile(alphabet, basis.responses(squared, alphabet))
    assert machine.run((2, 1)) == (4, 9)
    assert machine.run((-2, 1)) == (4, 1)
    assert machine.run(alphabet) == tuple(squared([alphabet[:i] for i in range(1, 7)]))
    assert machine.run(()) == ()
    assert machine.run((1, 3)) is None


def test_batch_and_response_order_with_text_symbols():
    calls = []

    def query(inputs):
        calls.append(inputs)
        return [len(s) for s in inputs]

    basis = identify(query, ["a", "b", "ab"], ["", "b"])
    assert calls.pop() == [
        ("a",),
        ("a", "b"),
        ("b",),
        ("b", "b"),
        ("a", "b"),
        ("a", "b", "b"),
    ]
    assert basis.prefixes == (("a",), ("a", "b"))
    columns = basis.responses(query, "xy")
    assert calls.pop() == [
        tuple(p + x + s) for p in ("", "a", "ab") for s in ("", "b") for x in "xy"
    ]
    assert columns == ((1, 1), (2, 2), (2, 2), (3, 3), (3, 3), (4, 4))
    assert basis.compile("xy", columns).run("yxy") == (1, 2, 3)


def test_rational_update_rejects_fraction_even_in_hidden_coordinate():
    # Identity basis scaled by two. The transition preserves the answer
    # and halves the prediction on the second suffix.
    basis = identify(lambda _: [2, 0, 0, 2], ["a", "b"], ["", "b"])
    machine = basis.compile("c", ((5,), (4,), (2,), (0,), (0,), (1,)))
    assert machine.run("ccc") == (5, 5, 5)
    assert machine.run("cccc") is None


def test_rank_incomplete_and_missing_data():
    axes = [(1,), (2,), (3,)], [(), (1,), (2,)]
    assert identify(squared, *axes, limit=2) is None
    assert identify(lambda xs: [0 for _ in xs], *axes) is None
    assert identify(lambda xs: [len(x) - 1 for x in xs], ["a"], ["", "a"]) is None
    assert identify(lambda xs: [None] * len(xs), *axes) is None
    basis = identify(squared, *axes)
    assert basis.responses(lambda xs: [None] * len(xs), "a") is None
    assert basis.compile("a", None) is None
    assert basis.compile("a", [(0,)] * 11 + [(None,)]) is None


def test_malformed_axes_queries_alphabets_and_columns():
    with pytest.raises(ValueError, match="prefix"):
        identify(squared, [()], [()])
    with pytest.raises(ValueError, match="suffix"):
        identify(squared, [(1,)], [(1,)])
    with pytest.raises(ValueError, match="answer"):
        identify(lambda _: [], [(1,)], [()])
    basis = identify(squared, [(1,)], [()])
    with pytest.raises(ValueError, match="answer"):
        basis.responses(lambda xs: [0] * (len(xs) + 1), [1])
    with pytest.raises(ValueError, match="distinct"):
        basis.responses(squared, [1, 1])
    with pytest.raises(ValueError, match="distinct"):
        basis.compile("xx", [(1, 2), (3, 4)])
    with pytest.raises(ValueError, match="columns"):
        basis.compile("x", [(1,)])
    with pytest.raises(ValueError, match="symbol"):
        basis.compile("xy", [(1,), (2, 3)])
    with pytest.raises(ValueError, match="symbol"):
        basis.compile("x", [1, 2])
    with pytest.raises(ValueError, match="integer"):
        basis.compile("x", [(1,), (2.0,)])


def test_short_contexts_can_fit_and_still_fail_on_longer_inputs():
    def teacher(inputs):
        return [int(len(seq) < 4) for seq in inputs]

    basis = identify(teacher, ["a"], ["", "a"])
    machine = basis.compile("a", basis.responses(teacher, "a"))
    assert machine.run("aaaa") == (1, 1, 1, 1)
    assert teacher([tuple("aaaa")]) == [0]


def test_replay_distinguishes_fitting_the_table_from_running_the_learned_rule():
    def quarters(xs):
        return [len(x) // 4 for x in xs]

    def fit(rows, columns):
        basis = identify(quarters, ["a" * i for i in rows], ["a" * j for j in columns])
        return basis, basis.compile("a", basis.responses(quarters, "a"))

    # An incomplete table suggests the count increases again at seven.
    small, early = fit([5, 1, 2, 3], [0, 4, 2, 1])
    assert early.run("a" * 7)[-1] == 2
    assert not small.reproduced_by(early)
    full, machine = fit(range(1, 6), range(6))
    assert machine.run("a" * 7)[-1] == 1
    assert small.reproduced_by(machine)
    assert full.reproduced_by(machine)
    assert not full.reproduced_by(None)
    assert not full.reproduced_by(full.compile("b", full.responses(quarters, "b")))
