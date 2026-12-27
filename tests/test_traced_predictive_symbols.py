import pytest

from experiments.traced_fragments.predictive import identify
from experiments.traced_fragments.predictive_symbols import learn_symbols
from experiments.traced_fragments.words import vocabulary


def test_learn_response_changes_once_across_machines():
    inputs = [-2, -1, 0, 1, 2]
    tables = {"a": [inputs, [v + 2 for v in inputs]], "b": [[v - 1 for v in inputs]]}
    student = learn_symbols(
        [w for w in vocabulary() if w.name == "neg"], inputs, tables, limits=(10,)
    )
    assert len(student.fits) == 1
    assert student.predict([20]) == {"a": None, "b": None}

    inputs = [0, 1, -1, 2]
    tables = {"a": [inputs, [v + 2 for v in inputs]], "b": [[v - 1 for v in inputs]]}
    words = [w for w in vocabulary() if w.name in {"add", "inc", "dec"}]
    student = learn_symbols(words, inputs, tables)
    assert len(student.fits) == 1
    assert student.predict([20, -7]) == {"a": ((20, -7), (22, -5)), "b": ((19, -8),)}
    direct = learn_symbols(words, inputs, tables, center=False)
    assert len(direct.fits) == 3


def test_symbolic_machine_runs_without_querying_new_symbols():
    def query(rows):
        assert all(-2 <= x <= 2 for row in rows for x in row)
        return [sum(row) for row in rows]

    prefixes = [(0,), (1,), (-1,)]
    basis = identify(query, prefixes, [(), *prefixes])
    alphabet = [0, 1, -1, 2, -2]
    tables = {"sum": basis.responses(query, alphabet)}
    words = [w for w in vocabulary() if w.name == "add"]
    fitted = learn_symbols(words, alphabet, tables)
    new = [45, 80, -90]
    machine = basis.compile(new, fitted.predict(new)["sum"])
    assert machine.run(new) == (45, 125, 35)


def test_incomplete_symbol_lessons_are_invalid():
    for alphabet, table in [([1, 1], [(1, 1)]), ([0], [(None,)]), ([1, 2], [(1,)])]:
        with pytest.raises(ValueError):
            learn_symbols([], alphabet, {"f": table})
