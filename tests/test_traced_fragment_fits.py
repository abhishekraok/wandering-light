from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program


def solver_with(*names):
    return Solver([word for word in vocabulary() if word.name in names])


def test_collects_fits_in_discovery_order_and_matches_first_fit():
    inputs, outputs = ("2 2 5", "2 2 8"), ("4", "4")
    solver = solver_with("add", "mul")
    plain = solver.solve(inputs, outputs, attempts=100)
    assert plain == solver.solve(inputs, outputs, attempts=100, fits=1)
    assert "candidates" not in plain
    result = solver.solve(inputs, outputs, attempts=100, fits=2)
    assert result["termination"] == "found"
    assert result["program"] == plain["program"]
    assert result["actions"] == plain["actions"]
    first, second = result["candidates"]
    assert first["actions"][-1] == "add"
    assert second["actions"][-1] == "mul"
    assert first["attempts"] == plain["attempts"] < second["attempts"]
    assert second["attempts"] == result["attempts"]
    assert first["cost"] == second["cost"] == 11
    for candidate in result["candidates"]:
        for given, wanted in zip(inputs, outputs, strict=True):
            actual, _ = run_program(
                candidate["program"], parse_stack(given, basis=BASIS)
            )
            assert actual == parse_stack(wanted, basis=BASIS)


def test_further_candidates_can_use_an_input_that_already_fits():
    solver = solver_with("min2")
    result = solver.solve(("1 4", "2 5"), ("1", "2"), attempts=10, fits=2)
    first, second = result["candidates"]
    assert first["actions"] == ("copy-1",)
    assert second["actions"] == ("copy-0", "copy-1", "min2")
    hidden = parse_stack("8 3", basis=BASIS)
    assert run_program(second["program"], hidden)[0] == parse_stack("3", basis=BASIS)


def test_returns_partial_forward_fits_at_budget_without_extra_work():
    solver = solver_with("1", "2")
    result = solver.solve(("12", "19"), ("1", "1"), attempts=1, fits=2)
    assert result["termination"] == "found_budget"
    assert result["attempts"] == 1
    assert result["executions"] == 1
    assert len(result["candidates"]) == 1
    assert result["actions"] == ("1",)


def test_returns_partial_forward_fits_on_exhaustion():
    solver = solver_with("1", "2")
    result = solver.solve(("12", "19"), ("1", "1"), attempts=50, fits=2)
    assert result["termination"] == "found_exhausted"
    assert result["attempts"] == 2
    assert result["candidates"][0]["attempts"] == 1


def test_uses_reserved_work_for_more_forward_fits_after_copy_hit():
    solver = solver_with("1", "2")
    result = solver.solve(("1", "1"), ("1", "1"), attempts=2, fits=2, joins=1.0)
    assert result["termination"] == "found"
    assert result["join_attempts"] == 0
    assert result["attempts"] == 1
    first, second = result["candidates"]
    assert first["actions"] == ("copy-0",)
    assert first["attempts"] == 0
    assert first["cost"] == 3
    assert second["actions"] == ("1",)


def test_join_is_single_candidate_when_forward_search_misses():
    solver = solver_with("pack2")
    result = solver.solve(
        ("11 17", "7 -5"), ("(11 17)", "(7 -5)"), attempts=2, fits=2, joins=1.0
    )
    assert result["termination"] == "found"
    assert result["joined"]
    assert len(result["candidates"]) == 1
    assert result["candidates"][0]["actions"][-1] == "pack2"
    assert result["candidates"][0]["attempts"] == result["attempts"] == 2


def test_reports_no_candidates_when_forward_and_join_miss():
    solver = solver_with("1")
    result = solver.solve(("11", "7"), ("17", "15"), attempts=2, fits=2, joins=1.0)
    assert result["termination"] == "budget"
    assert result["candidates"] == []
    assert result["program"] is None
