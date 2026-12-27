import pytest

from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import Word

DOUBLE = Word("double", "i", 30, ("dup", "add"), False)
ADD = Word("add", "ii", 30, ("add",), True)
INC = Word("inc", "i", 1, ("1", "add"), False)
TWIN = Word("twin", "i", 1, ("1", "swap", "add"), False)
ASK = (("0 0 0 0", "0 0 0 1", "4 2 6 7", "5 3 8 9"), ("2", "2", "6", "8"))
RULES = [
    (0, 0, "i", ("drop", "1"), 1),
    (0, 0, "i", ("1", "sub"), 1),
    (0, 0, "i", ("1", "1", "add", "div"), 1),
]


def compare(words, data, attempts, joins, **options):
    def solve(refine):
        solver = Solver(words, lazy=True, refine_joins=refine, **options)
        return solver.solve(*data, attempts=attempts, joins=joins)

    plain, refined = solve(False), solve(True)
    # A nonmatching column might never be executed in full or enter the chart.
    assert refined["executions"] < plain["executions"]
    for key in plain.keys() - {"executions", "retained"}:
        assert refined[key] == plain[key], key
    return refined


@pytest.mark.parametrize(
    ("attempts", "joins", "early", "probes"),
    [(12, 1 / 3, None, 0), (60, 1 / 3, True, 4), (25, 0.8, False, 3)],
)
def test_join_refinement_preserves_first_representative(attempts, joins, early, probes):
    # Every pending result starts with 1. The first two guesses (1,1,1,1)
    # and (1,1,5,7) miss. The third (1,1,3,4) needs a saved sibling after
    # the original bucket drained. Inc and twin agree on every example.
    # The last configuration misses early with just inc(copy-0) screened.
    row = compare(
        [DOUBLE, INC, TWIN],
        ASK,
        attempts,
        joins,
        inverses=RULES,
        early_joins=early is not None,
    )
    assert row["joined"] and row["inverse_rule"] == 2
    assert row["actions"] == ("copy-2", "inc", "double")
    assert row["cost"] == 34 and row["attempts"] == 12
    if early is not None:
        assert row["early_joined"] is early
    assert row.get("early_join_attempts", 0) == probes
    assert row["join_attempts"] == (7 if early is False else 4)


@pytest.mark.parametrize("inverses", [None, [(0, 1, "ii", ("sub",), 1)]])
def test_known_operand_can_be_completed_after_a_prefix_miss(inverses):
    # Subtracting copy-3 first asks for (1,0,7,0). It splits the very
    # proposals later needed as independent known operand and complement.
    data = (("1 0 0 0", "8 5 4 2", "3 6 1 7", "8 3 2 4"), ("2", "8", "10", "8"))
    words = [ADD, INC, TWIN]
    # Both caps allow eight screens. The smaller reserve runs out before
    # it can pay for both the last probe and forward verification.
    miss = compare(words, data, 13, 0.45, inverses=inverses)
    assert miss["program"] is None
    assert (miss["attempts"], miss["join_attempts"]) == (12, 4)
    hit = compare(words, data, 14, 0.45, inverses=inverses)
    assert hit["joined"] and hit["cost"] == 38
    assert (hit["attempts"], hit["join_attempts"]) == (14, 6)
    assert hit["actions"] == ("copy-0", "inc", "copy-1", "inc", "add")


def test_refinement_requires_deferred_work_and_an_attempt_reserve():
    with pytest.raises(ValueError, match="lazy search"):
        Solver([INC], refine_joins=True)
    solver = Solver([INC], lazy=True, refine_joins=True)
    with pytest.raises(ValueError, match="attempt-based"):
        solver.solve(("1",), ("2",), attempts=50)
    with pytest.raises(ValueError, match="attempt-based"):
        solver.solve(("1",), ("2",), attempts=50, joins=0.5, forward_fraction=0.5)
