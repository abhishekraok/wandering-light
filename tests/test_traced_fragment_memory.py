from concurrent.futures import ThreadPoolExecutor

import pytest

from experiments.traced_fragments.search import SearchMemory, Solver
from experiments.traced_fragments.words import Word

INC = Word("learn-0", "i", 1, ("1", "add"), False)
SQ = Word("learn-0", "i", 2, ("dup", "mul"), False)
INPUTS, OUTPUTS = ("2", "3", "5"), ("4", "9", "25")


def compare(retry, cold):
    assert retry["executions"] < cold["executions"]
    assert {k: v for k, v in retry.items() if k not in {"executions", "memory"}} == {
        k: v for k, v in cold.items() if k != "executions"
    }


@pytest.mark.parametrize("lazy", [False, True])
def test_repriced_reordered_menu_and_recycled_name(lazy):
    # The old miss is now in slot one. Binding by name or menu position
    # would give the new square operation the old increment's result.
    first = Solver([INC], lazy=lazy)
    second = Solver([SQ, INC._replace(name="new")], lazy=lazy)
    with SearchMemory() as memo:
        data = INPUTS, OUTPUTS
        miss = first.solve(*data, attempts=1, costs=[8], memory=memo)
        assert miss["program"] is None
        assert miss["memory"] == memo.info()
        assert memo.info()["bytes"] > 0 and memo.info()["entries"] > 0
        retry = second.solve(*data, attempts=2, costs=[2, 1], memory=memo)
        assert retry["actions"] == ("copy-0", "learn-0")
        compare(retry, second.solve(*data, attempts=2, costs=[2, 1]))


def test_duplicate_operations_do_not_merge_slots():
    solver = Solver([INC, INC._replace(name="alias")])
    with SearchMemory() as memo:
        Solver([INC]).solve(INPUTS, OUTPUTS, attempts=1, memory=memo)
        retry = solver.solve(INPUTS, OUTPUTS, attempts=2, memory=memo)
        compare(retry, solver.solve(INPUTS, OUTPUTS, attempts=2))
        assert retry["executions"] == len(INPUTS)


def test_cannot_reuse_a_success_for_a_redefined_word_or_another_pair():
    changed = Solver([INC])
    cold = changed.solve(INPUTS, OUTPUTS, attempts=1)
    assert cold["program"] is None and "memory" not in cold
    with SearchMemory() as pair:
        first = Solver([SQ]).solve(INPUTS, OUTPUTS, attempts=1, memory=pair)
        assert first["program"]
        retry = changed.solve(INPUTS, OUTPUTS, attempts=1, memory=pair)
        assert retry["program"] is None
        assert retry["executions"] == cold["executions"]
    with SearchMemory() as pair:
        assert pair.info()["entries"] == 0
        fresh = changed.solve(INPUTS, OUTPUTS, attempts=1, memory=pair)
        assert fresh["executions"] == cold["executions"]


def test_typed_nontrivial_quotation_and_fresh_inverse_rules():
    given = ("(2 3)", "(4 5)")
    wanted = ("(3 4)", "(5 6)")
    word = Word("map-inc", "l", 30, ("[", "1", "add", "]", "map"), False)
    wrong = (0, 0, "l", ("dup",), 1)
    correct = (0, 0, "l", ("[", "1", "sub", "]", "map"), 1)
    with SearchMemory() as memo:
        bad = Solver([word], inverses=[wrong]).solve(
            given, wanted, attempts=2, joins=1, memory=memo
        )
        assert bad["program"] is None
        solver = Solver([word], inverses=[correct], cache_calls=True)
        retry = solver.solve(given, wanted, attempts=2, joins=1, memory=memo)
        assert retry["joined"] and retry["inverse_rule"] == 0
        # Inverse probes are always fresh, even when forward verification hits.
        assert retry["executions"] == 4
    with SearchMemory() as fresh:
        solver.solve(given, wanted, attempts=2, joins=1, memory=fresh)
        again = solver.solve(given, wanted, attempts=2, joins=1, memory=fresh)
        compare(again, solver.solve(given, wanted, attempts=2, joins=1))
        assert again["executions"] == 2


def test_request_identity_ownership_and_close():
    solver = Solver([INC], lazy=True)
    memo = SearchMemory()
    try:
        solver.solve(INPUTS, OUTPUTS, attempts=1, memory=memo)
        with pytest.raises(ValueError, match="ordered"):
            solver.solve(INPUTS[::-1], OUTPUTS[::-1], attempts=1, memory=memo)
        with pytest.raises(ValueError, match="ordered"):
            solver.solve(INPUTS, ("4", "9", "1"), attempts=1, memory=memo)
        with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="owner"):
            pool.submit(memo.close).result()
        solver.solve(INPUTS, OUTPUTS, attempts=5, memory=memo)
        with pytest.raises(RuntimeError, match="two solves"):
            solver.solve(INPUTS, OUTPUTS, attempts=1, memory=memo)
    finally:
        memo.close()
    memo.close()
    with pytest.raises(RuntimeError, match="closed"):
        memo.info()
    with pytest.raises(RuntimeError, match="closed"):
        solver.solve(INPUTS, OUTPUTS, attempts=1, memory=memo)
