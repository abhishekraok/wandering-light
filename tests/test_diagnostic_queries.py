import pytest

from experiments.diagnostic_queries import Match, build_plans

ONE = (int,)
PANEL = [(0,), (1,), (2,), (3,)]


def test_identification_uses_informative_inputs_and_preserves_ties():
    rows = {"zero": [0, 0, 0, 0], "same": [0, 1, 2, 3], "alias": [0, 1, 2, 3]}
    plan = build_plans({ONE: PANEL}, {ONE: rows})[ONE]
    calls = []

    def invoke(xs):
        calls.append(xs)
        return xs[0]

    assert plan.identify(invoke, checks=0) == Match(("same", "alias"), (1,))
    assert calls == [(1,)]
    calls.clear()
    assert plan.identify(invoke) == Match(("same", "alias"), (1, 2, 3))
    assert calls == [(1,), (2,), (3,)]
    assert plan.identify(lambda xs: 8) == Match((), (1,))


def test_composition_finds_an_unfamiliar_behavior_after_recognition():
    rows = {ONE: {"swap": [0, 1, 3, 2]}}
    diverse = build_plans({ONE: PANEL}, rows)[ONE]
    learned = build_plans({ONE: PANEL}, rows, strategy="compose")[ONE]
    # Applying the old swap twice predicts an identity. Only the last two
    # inputs distinguish it, and one challenge suffices to reject it.
    assert diverse.identify(lambda x: x[0]) == Match(("swap",), (0, 1))
    assert learned.identify(lambda x: x[0]) == Match((), (2,))
    assert learned.identify(lambda x: rows[ONE]["swap"][x[0]]) == Match(
        ("swap",), (2, 0)
    )


def test_an_unobserved_composition_provides_no_evidence():
    rows = {ONE: {"f": [18, 2, 1, None]}}
    plan = build_plans({ONE: PANEL}, rows, strategy="compose")[ONE]
    assert plan.identify(lambda x: x[0]) == Match((), (1,))


def test_failed_responses_and_equal_values_of_different_kinds():
    rows = {ONE: {"fails": [None], "flag": [True], "number": [1]}}
    plan = build_plans({ONE: [(0,)]}, rows, strategy="compose")[ONE]
    assert plan.identify(lambda x: None) == Match(("fails",), (0,))
    assert plan.identify(lambda x: 1) == Match(("number",), (0,))
    assert plan.identify(lambda x: True) == Match(("flag",), (0,))


def test_compose_with_one_input_of_a_binary_operation():
    two = (int, int)
    inputs = {ONE: PANEL, two: [(x, 0) for (x,) in PANEL]}
    rows = {ONE: {"swap": [0, 1, 3, 2]}, two: {"first": ["0", "1", "2", "3"]}}
    plan = build_plans(inputs, rows, strategy="compose")[two]
    assert plan.identify(lambda xs: str(rows[ONE]["swap"][xs[0]])) == Match((), (2,))
    assert plan.identify(lambda xs: str(xs[0]), checks=1) == Match(("first",), (2,))


def test_empty_signature_and_a_single_available_test():
    plan = build_plans({(): [()]}, {(): {"constant": [5]}})[()]
    assert plan.identify(lambda xs: 5) == Match(("constant",), (0,))
    assert plan.identify(lambda xs: 5, checks=0) == Match(("constant",), ())
    with pytest.raises(ValueError):
        plan.identify(lambda xs: 5, checks=3)


@pytest.mark.parametrize(
    ("inputs", "outputs"),
    [([], []), ([(1,), (1,)], [1, 2]), ([(1,)], []), ([("1",)], [1])],
)
def test_invalid_tables(inputs, outputs):
    with pytest.raises(ValueError):
        build_plans({ONE: inputs}, {ONE: {"call": outputs}})
