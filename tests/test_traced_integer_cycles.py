import pytest

from experiments.traced_fragments.edit_state import learn_edits
from experiments.traced_fragments.integer_cycles import extend_integers


def _learn(procedure):
    return learn_edits(
        lambda batch: [procedure(h) for h in batch],
        reversed(range(-6, 7)),
        [(0, 1), (1, 1), (1, 0, 2), (1, 1, 1, 1)],
        repeat=True,
    )


@pytest.mark.parametrize(
    "procedure",
    [
        lambda h: sum(map(abs, h)) // 2,
        lambda h: (sum(h) // 2) % 2,
        lambda h: sum(h) // 3,
        lambda h: sum(max(0, abs(x) - 2) for x in h),
    ],
)
def test_jump_in_both_directions(procedure):
    m = _learn(procedure)
    huge = 10**100 + 1
    xs = (-huge, 7, -8, 0, 10, -11, 12, -1, huge)
    extended = extend_integers(m, iter(xs))
    assert extended.run(xs) == tuple(procedure(xs[:j]) for j in range(1, len(xs) + 1))
    assert extended.run([20]) is None
    assert m.run(xs) is None
    assert all(extended.initial[x] == row for x, row in m.initial.items())
    assert all(extended.transitions[k] == row for k, row in m.transitions.items())


def test_equal_emissions_can_have_different_destinations():
    # The first answer is zero for every item. Its parity matters one step later.
    def previous(h):
        return sum(x % 2 for x in h[:-1])

    m = extend_integers(_learn(previous), [-10, 13])
    assert m.run([-10, 0]) == (0, 0)
    assert m.run([13, 0]) == (0, 1)


def test_insufficient_evidence_and_a_hidden_threshold():
    assert extend_integers(_learn(lambda h: sum(x * x for x in h)), [12]) is None
    m = _learn(lambda h: sum(x > 6 for x in h))
    assert extend_integers(m, [7]).run([7]) == (0,)


def test_requires_integer_grid_and_integer_outputs():
    with pytest.raises(ValueError, match="interval"):
        extend_integers(learn_edits(lambda hs: [len(h) for h in hs], [0, 2], []), [5])
    with pytest.raises(ValueError, match="answers"):
        extend_integers(_learn(tuple), [7])
    with pytest.raises(ValueError, match="symbols"):
        extend_integers(_learn(sum), [1.0])
