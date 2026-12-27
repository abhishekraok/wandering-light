import pytest

from experiments.traced_fragments.predictive import identify
from experiments.traced_fragments.predictive_cross import identify_sparse


def test_interaction_finds_a_rare_pair_absent_from_both_matchings():
    batches = []

    def teacher(inputs):
        batches.append(inputs)
        return [1 + row.count("a") for row in inputs]

    basis = identify_sparse(teacher, "bcadefgh", ["", *"abcdefgh"])
    assert batches[3] == [("a", "a")]
    asked = [x for batch in batches for x in batch]
    assert len(set(asked)) == len(asked) < 8 * 9
    assert basis.matrix == ((1, 2), (2, 3))
    machine = basis.compile("ab", basis.responses(teacher, "ab"))
    assert machine.run("aaaba") == (2, 3, 4, 4, 5)
    assert identify_sparse(teacher, "bcadefgh", ["", *"abcdefgh"], limit=1) is None


@pytest.mark.parametrize(("n", "m"), [(7, 11), (11, 7)])
def test_exact_elimination_handles_both_shapes_and_large_negative_integers(n, m):
    def teacher(xs):
        return [-(2**83 + 1) * (sum(x) + 1) ** 3 for x in xs]

    prefixes = [(i,) for i in range(n)]
    suffixes = [(), *((i + 1,) for i in range(m))]
    dense = identify(teacher, prefixes, suffixes)
    sparse = identify_sparse(teacher, prefixes, suffixes, seed=8)
    assert len(sparse.matrix) == len(dense.matrix) == 4
    assert identify_sparse(teacher, prefixes, suffixes, seed=8, limit=3) is None
    alphabet = [0, -1, 5, 4, 12]
    machine = sparse.compile(alphabet, sparse.responses(teacher, alphabet))
    assert machine.run(alphabet) == tuple(teacher([alphabet[:j] for j in range(1, 6)]))


def test_only_empty_suffix_and_incomplete_data():
    basis = identify_sparse(lambda xs: [len(x) for x in xs], ["a", "bc"], [""])
    assert basis.matrix == ((1,),)
    assert identify_sparse(lambda xs: [0] * len(xs), ["a"], [""]) is None
    assert identify_sparse(lambda xs: [None] * len(xs), ["a"], [""]) is None

    def partial(xs):
        return [None if len(x) > 1 else 1 for x in xs]

    assert identify_sparse(partial, ["a"], ["", "b"]) is None
    with pytest.raises(ValueError, match="one answer"):
        identify_sparse(lambda _: [], ["a"], [""])
    with pytest.raises(ValueError, match="integer"):
        identify_sparse(lambda _: [1.5], ["a"], [""])
    with pytest.raises(ValueError, match="prefix"):
        identify_sparse(partial, [""], [""])
    with pytest.raises(ValueError, match="suffix"):
        identify_sparse(partial, ["a"], ["b"])
