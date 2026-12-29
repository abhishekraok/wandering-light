from itertools import product

import pytest

from experiments.traced_fragments.edit_state import learn_edits


def test_odd_remainder_changes_the_next_answer():
    calls = []

    def teacher(rows):
        calls.extend(rows)
        return [sum(map(abs, h)) // 2 for h in rows]

    alphabet = [0, 1, -2, 3]
    checks = [(1, 1), (3, 0, 1)]
    assert learn_edits(teacher, alphabet, checks, limit=1) is None
    calls.clear()
    m = learn_edits(teacher, alphabet, checks)
    assert m.suffixes == ((1,),)
    assert len(m.representatives) == 2
    assert len(set(calls)) == len(calls)
    assert m.start(0)[0] == m.start(1)[0]
    assert m.start(0) != m.start(1)
    for h in product(alphabet, repeat=5):
        assert m.run(h) == tuple(sum(map(abs, h[:j])) // 2 for j in range(1, 6))
    assert m.run(()) == ()
    assert m.run([0, 99]) is None
    assert m.run([99]) is None
    assert m.step(None, 1) is None


def test_delayed_effect_requires_a_longer_suffix():
    def teacher(rows):
        return [sum(h[i : i + 3] == (0, 1, 2) for i in range(len(h) - 2)) for h in rows]

    m = learn_edits(teacher, range(3), [(0, 1, 2), (1, 1, 2), (0, 0, 1, 2)])
    assert len(m.representatives) == 3
    assert (1, 2) in m.suffixes
    assert m.run((0, 1, 2, 0, 1, 2)) == (0, 0, 1, 1, 1, 2)


def test_front_edit_shares_queries_with_a_failed_end_edit():
    calls = []

    def reverse(rows):
        calls.extend(rows)
        return [h[::-1] for h in rows]

    m = learn_edits(reverse, "abc", ["aac", "acb"], limit=1)
    assert m.reverse
    assert m.run("abc") == (("a",), ("b", "a"), ("c", "b", "a"))
    assert len(set(calls)) == len(calls)


def test_suffix_deletion_can_refuse_an_unseen_history():
    def teacher(rows):
        return [(h[-1],) for h in rows]

    # On the questions so far, the learner can get away with replacing 'a'.
    m = learn_edits(teacher, "ab", [])
    assert m.run("ab") == (("a",), ("b",))
    assert m.run("bb") is None
    m = learn_edits(teacher, "ab", ["bb"])
    assert m.run("baba") == (("b",), ("a",), ("b",), ("a",))


def test_repeating_before_a_known_suffix_distinguishes_leading_spaces():
    def normalized(rows):
        return [len(" ".join("".join(h).split())) for h in rows]

    checks = ["ab", "a a"]
    m = learn_edits(normalized, "ab ", checks)
    assert m.run("  a")[-1] != 1
    m = learn_edits(normalized, "ab ", checks, repeat=True)
    assert len(m.representatives) == 3
    assert m.run("  ab  a ") == (0, 0, 1, 2, 2, 2, 4, 4)


def test_missing_answer_and_discovery_caps():
    asked = []

    def teacher(rows):
        asked.extend(rows)
        return [len(h) for h in rows]

    assert learn_edits(teacher, "xyz", [], max_queries=2) is None
    assert not asked
    assert learn_edits(teacher, "xyz", [], max_queries=5) is None
    assert set(asked) == {("x",), ("y",), ("z",)}
    assert learn_edits(teacher, "xyz", [], max_queries=6).run("zyx") == (1, 2, 3)
    assert learn_edits(lambda xs: [None] * len(xs), "xyz", []) is None


@pytest.mark.parametrize(
    ("alphabet", "checks"), [("", []), ("xx", []), ("x", ["xy"]), ("x", [""])]
)
def test_invalid_inputs(alphabet, checks):
    with pytest.raises(ValueError):
        learn_edits(lambda xs: [], alphabet, checks)


def test_invalid_answers():
    with pytest.raises(ValueError, match="one answer"):
        learn_edits(lambda xs: [], [0], [])
    with pytest.raises(ValueError, match="consistent"):
        learn_edits(lambda xs: [0, ()], [0, 1], [])
