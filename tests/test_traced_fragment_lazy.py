import pytest

from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary


def solver_with(*names):
    return Solver([word for word in vocabulary() if word.name in names])


def test_lazy_first_fit_skips_unneeded_examples():
    solver = solver_with("inc", "sq")
    inputs, outputs = ("2", "3", "5"), ("4", "9", "25")
    eager = solver.solve(inputs, outputs, attempts=100)
    lazy = Solver(solver.words, lazy=True).solve(inputs, outputs, attempts=100)
    assert eager["actions"] == lazy["actions"] == ("copy-0", "sq")
    assert eager["program"] == lazy["program"]
    assert eager["attempts"] == lazy["attempts"] == 2
    assert eager["executions"] == 6
    assert lazy["executions"] == 4


@pytest.mark.parametrize(
    ("inputs", "outputs", "names", "costs", "expected"),
    [
        (
            ("2", "3", "5"),
            ("5", "10", "26"),
            ("inc", "sq"),
            (1, 1),
            ("copy-0", "sq", "inc"),
        ),
        (
            ("2 3", "4 5", "6 8"),
            ("5", "9", "14"),
            ("1", "inc", "add"),
            (1, 4, 1),
            ("copy-0", "copy-1", "add"),
        ),
        (
            ("2", "3", "5"),
            ("4", "6", "10"),
            ("sq", "add"),
            (1, 4),
            ("copy-0", "copy-0", "add"),
        ),
    ],
)
def test_lazy_promotion_preserves_first_fit_and_attempt_count(
    inputs, outputs, names, costs, expected
):
    solver = solver_with(*names)
    eager = solver.solve(inputs, outputs, costs=costs, attempts=100)
    lazy = Solver(solver.words, lazy=True).solve(
        inputs, outputs, costs=costs, attempts=100
    )
    for field in ("termination", "program", "actions", "cost", "attempts"):
        assert eager[field] == lazy[field]
    assert lazy["actions"] == expected
    assert lazy["executions"] <= eager["executions"]


def test_a_screen_hit_alone_cannot_solve_or_merge_effects():
    # inc and sq agree on the first pair (0 → 1 for inc, 1 → 1 for sq
    # on different operands). They diverge on the next pair.
    solver = solver_with("inc", "sq", "add")
    data = (("0 1", "4 2", "7 3"), ("2", "9", "17"))
    eager = solver.solve(*data, attempts=100)
    lazy = Solver(solver.words, lazy=True).solve(*data, attempts=100)
    assert lazy["program"] and lazy["program"] == eager["program"]
    assert lazy["attempts"] == eager["attempts"]


@pytest.mark.parametrize(
    ("word", "goal"),
    [
        ("add", ("19", "66")),
        ("sub", ("5", "22")),
        ("pack2", ("(11 12)", "(43 44)")),
    ],
)
def test_join_can_request_a_pending_operand_on_either_side(word, goal):
    solver = solver_with("inc", word)
    prices = [30 if w.name == word else 3 for w in solver.words]
    # One forward attempt screens inc(top), then the join needs that column.
    options = {"costs": prices, "attempts": 8, "joins": 0.875}
    data = (("7 11", "22 43"), goal)
    eager = solver.solve(*data, **options)
    lazy = Solver(solver.words, lazy=True).solve(*data, **options)
    assert eager["joined"] and lazy["joined"]
    assert eager["program"] == lazy["program"]
    assert lazy["attempts"] <= 8


def test_lazy_joins_use_materialized_input_copies():
    solver = solver_with("add")
    result = Solver(solver.words, lazy=True).solve(
        ("11 17", "7 -5"), ("28", "2"), attempts=8, joins=1.0
    )
    assert result["actions"] == ("copy-0", "copy-1", "add")
    assert result["joined"]
    assert result["attempts"] == result["join_attempts"] <= 8


@pytest.mark.parametrize("extra", [{"fits": 2}, {"trace": True}, {"effect": []}])
def test_lazy_rejects_other_search_modes(extra):
    solver = solver_with("inc")
    with pytest.raises(ValueError, match="lazy search"):
        Solver(solver.words, lazy=True).solve(("2",), ("3",), attempts=10, **extra)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize(
    ("word", "inputs", "outputs"),
    [
        ("map-add", ("(1 2 2) 3", "(1 2 2) 5"), ("(4 5 5)", "(6 7 7)")),
        ("filter-even?", ("(1 2 2 3)", "(1 2 4 2)"), ("(2 2)", "(2 4 2)")),
        ("sum", ("(1 2 2)", "(1 2 4)"), ("5", "7")),
    ],
)
def test_call_cache_respects_captures_and_is_local_to_one_question(
    lazy, word, inputs, outputs
):
    words = solver_with(word).words
    clean = Solver(words, lazy=lazy)
    cached = Solver(words, lazy=lazy, cache_calls=True)
    for x, y in [(inputs, outputs), (inputs[::-1], outputs[::-1])]:
        expected = clean.solve(x, y, attempts=20)
        assert expected["program"] and expected["actions"][-1] == word
        assert cached.solve(x, y, attempts=20) == expected


def test_repeated_calls_still_need_full_word_fuel():
    from experiments.traced_fragments.words import Word

    # An inner 16-op call repeated across the list exceeds the 2048 fuel budget.
    op = Word("add-eight", "l", 3, ("[", *(("1", "add") * 8), "]", "map"), False)

    def seq(v, n):
        return "(" + " ".join([str(v)] * n) + ")"

    for n in [80, 140]:
        q = ((seq(0, n),), (seq(8, n),))
        original = Solver([op]).solve(*q, attempts=1)
        assert bool(original["program"]) == (n == 80)
        assert Solver([op], cache_calls=True).solve(*q, attempts=1) == original
