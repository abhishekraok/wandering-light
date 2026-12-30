import pytest

from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import Word

TAIL = Word("tail", "l", 1, ("uncons", "drop"), False)
SUM = Word("sum", "l", 1, ("0", "[", "add", "]", "fold"), False)
INC = Word("inc", "i", 4, ("1", "add"), False)
ADD = Word("add", "ii", 30, ("add",), True)


def compare(plain, delayed, *data, **options):
    expected = plain.solve(*data, **options)
    actual = delayed.solve(*data, **options)
    assert actual["program"] and actual["executions"] <= expected["executions"]
    for key in expected.keys() - {"executions", "retained"}:
        assert actual[key] == expected[key], key
    return actual, expected


def test_mixed_layer_delays_only_the_unused_columns_and_keeps_them_for_later():
    words = [TAIL, SUM, INC]
    plain = Solver(words, lazy=True)
    delayed = Solver(words, lazy=True, delay_by_type=True)
    inputs = ("(1 2 3)", "(4 5 6)", "(7 8 9)")
    # Tail and sum both cost four on the input. Only the list is needed at five.
    short = ("(3)", "(6)", "(9)")
    fast, baseline = compare(plain, delayed, inputs, short, attempts=30)
    assert fast["actions"] == ("copy-0", "tail", "tail")
    assert fast["executions"] < baseline["executions"]
    # The integer survived the split. It is now consumed at cost eight.
    slow, _ = compare(plain, delayed, inputs, ("7", "16", "25"), attempts=30)
    assert slow["actions"] == ("copy-0", "sum", "inc")
    assert delayed.solve(inputs, short, attempts=30) == fast


def test_binary_right_slot_can_consume_a_literal_cheaper_than_an_input_read():
    words = [
        Word("nil", "", 1, ("nil",), False),
        Word("one", "", 1, ("1",), False),
        Word("cons", "li", 1, ("cons",), False),
    ]
    row, _ = compare(
        Solver(words, lazy=True),
        Solver(words, lazy=True, delay_by_type=True),
        ("(4 3)", "(2 7)"),
        ("(1)", "(1)"),
        attempts=10,
    )
    assert row["actions"] == ("nil", "one", "cons")


@pytest.mark.parametrize("inverses", [None, [(0, 1, "ii", ("sub",), 1)]])
@pytest.mark.parametrize(
    ("attempts", "joins", "early"), [(10, 0.6, None), (40, 0.5, True), (25, 0.8, False)]
)
def test_join_can_complete_a_delayed_integer(inverses, attempts, joins, early):
    # The zero screens at eight, after plain promotion of inc but before its
    # first consumer. The smaller checkpoint sees only tail and misses.
    words = [ADD, TAIL, INC, Word("zero", "", 8, ("0",), False)]
    opts = {
        "lazy": True,
        "refine_joins": True,
        "early_joins": early is not None,
        "inverses": inverses,
    }
    row, _ = compare(
        Solver(words, **opts),
        Solver(words, delay_by_type=True, **opts),
        ("(2) 7 11", "(4) 22 43"),
        ("19", "66"),
        attempts=attempts,
        joins=joins,
    )
    assert row["joined"] and row["actions"] == ("copy-0", "copy-1", "inc", "add")
    if early is not None:
        assert row["early_joined"] is early


@pytest.mark.parametrize(
    ("words", "shown", "limit", "reason"),
    [
        # The ordinary check is exactly at the end of the chart.
        (
            [Word("zero", "", 3, ("0",), False), ADD._replace(cost=157)],
            "(5)",
            1,
            "budget",
        ),
        # The zero was affordable before the last attempt. Its delayed
        # evaluation at 160 must not turn exhaustion into a budget stop.
        (
            [
                TAIL._replace(cost=3),
                Word("cons", "li", 4, ("cons",), False),
                Word("zero", "", 153, ("0",), False),
                Word("one", "", 159, ("1",), False),
            ],
            "5",
            2,
            "exhausted",
        ),
    ],
)
def test_delay_preserves_unsuccessful_termination(words, shown, limit, reason):
    for by_type in (False, True):
        solver = Solver(words, lazy=True, delay_by_type=by_type)
        result = solver.solve((shown,), ("99",), attempts=limit)
        assert result["termination"] == reason
        assert result["attempts"] == limit
        assert result["cost"] == 160


def test_delay_requires_lazy_search_without_a_join_clock():
    with pytest.raises(ValueError, match="lazy"):
        Solver([INC], delay_by_type=True)
    solver = Solver([INC], lazy=True, delay_by_type=True)
    with pytest.raises(ValueError, match="timed joins"):
        solver.solve(("1",), ("2",), attempts=20, joins=0.5, forward_fraction=0.5)


def test_probe_ignores_names_and_leaves_polymorphic_words_unscheduled():
    from experiments.traced_fragments.probe import predict_result_kinds
    from experiments.traced_fragments.words import vocabulary

    words = {w.name: w for w in vocabulary()}
    ops = [TAIL._replace(name="number"), SUM._replace(name="list"), ADD]
    ops.extend(words[name] for name in ("head", "fourth", "fifth"))
    ops.append(Word("never", "i", 1, ("drop",), False))
    assert predict_result_kinds(ops) == [2, 1, 1, 0, 0, 0, 0]


@pytest.mark.parametrize("by_type", [False, True])
@pytest.mark.parametrize("commutes", [False, True])
def test_probe_charges_partial_products_and_expands_them_when_consumed(
    by_type, commutes
):
    words = [
        ADD._replace(cost=1, commutes=commutes),
        Word("wrap", "i", 4, ("nil", "swap", "cons"), False),
    ]
    opts = {"lazy": True, "delay_by_type": by_type}
    ordinary = Solver(words, **opts)
    predicted = Solver(words, probe_types=True, **opts)
    shown = ("2 3", "4 7"), ("(5)", "(11)")
    for limit in range(1, 4):
        expected = ordinary.solve(*shown, attempts=limit)
        actual = predicted.solve(*shown, attempts=limit)
        assert actual["attempts"] == expected["attempts"] == limit
        assert actual["termination"] == expected["termination"] == "budget"
        assert actual["executions"] < expected["executions"]
    row, _ = compare(ordinary, predicted, *shown, attempts=100)
    assert row["actions"][-2:] == ("add", "wrap")


def test_probe_keeps_integers_for_pair_join():
    words = [
        INC._replace(cost=1),
        Word("pair", "ii", 30, ("nil", "swap", "cons", "swap", "cons"), False),
    ]
    opts = {"lazy": True, "delay_by_type": True, "refine_joins": True}
    row, _ = compare(
        Solver(words, **opts),
        Solver(words, probe_types=True, **opts),
        ("7 11", "22 43"),
        ("(8 12)", "(23 44)"),
        attempts=5,
        joins=0.6,
    )
    assert row["joined"]


def test_probe_requires_ordinary_lazy_schedule():
    for opts in ({}, {"lazy": True, "inverses": []}, {"lazy": True, "profile": True}):
        with pytest.raises(ValueError, match="type probes"):
            Solver([TAIL], probe_types=True, **opts)
    solver = Solver([TAIL], lazy=True, probe_types=True)
    with pytest.raises(ValueError, match="timed joins"):
        solver.solve(("(1 2)",), ("(2)",), attempts=10, joins=0.5, forward_fraction=0.5)
