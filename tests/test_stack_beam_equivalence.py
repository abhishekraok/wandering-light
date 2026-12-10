"""The `beam_solve` speedups are semantics-preserving (solved-program-cache, #151).

`0635935` replaced `key_of(product)` with the product itself in two places: the
hit test (`key_of(moved) == target` became `moved == outputs`) and the visited
set. Both rest on one claim -- **structural `==` on the closed `Value` union
induces exactly `value_key`'s partition** -- and every wall-clock and coverage
cell measured after that commit is wrong if the claim is wrong, silently,
because a divergence would change which nodes are pruned rather than raise.

`910cfa6` then turned the cyclic collector off for the duration of a search,
which cannot change semantics but is asserted here to be restored afterwards.

These tests pin the claim rather than the speed.
"""

from __future__ import annotations

import contextlib
import gc
import random

import numpy as np
from hypothesis import example, given, settings
from hypothesis import strategies as st

from wandering_light.stack_beam import (
    beam_solve,
    key_of,
    step_all_quiet,
)
from wandering_light.stack_machine import (
    Bool,
    Int,
    Lst,
    Mark,
    Sym,
    format_value,
    parse_stack,
    value_key,
)
from wandering_light.stack_pbe import BASIS, BY_NAME, OPS, build_task, draw_task
from wandering_light.stack_policy import OP_NAMES

# The pairs a careless implementation gets wrong: `True == 1` in plain Python,
# a symbol whose text is a digit, a symbol spelled like a mark, an empty
# quotation against a nil-ish symbol, and each of those nested one level down.
ADVERSARIAL = (
    Int(0),
    Bool(False),
    Int(1),
    Bool(True),
    Sym("0"),
    Sym("1"),
    Sym("MARK"),
    Mark(),
    Lst(()),
    Sym("nil"),
    Int(2**70),
    Int(-(2**70)),
    Lst((Int(1),)),
    Lst((Bool(True),)),
    Lst((Sym("1"),)),
    Lst((Lst(()),)),
)


def test_equality_and_value_key_agree_on_adversarial_pairs():
    """No two values compare equal unless their keys do, and vice versa."""
    for left in ADVERSARIAL:
        for right in ADVERSARIAL:
            assert (left == right) is (value_key(left) == value_key(right)), (
                f"{left!r} vs {right!r}"
            )


def test_equal_values_hash_alike():
    """The visited set is a set, so `__eq__` and `__hash__` must agree."""
    for left in ADVERSARIAL:
        for right in ADVERSARIAL:
            if left == right:
                assert hash(left) == hash(right), f"{left!r} vs {right!r}"


def test_the_two_partitions_of_reachable_products_have_the_same_size():
    """On products the search actually walks, `==` and `key_of` partition alike.

    Equal cardinality is the load-bearing check: the visited set dedups by
    `==` where it used to dedup by `key_of`, so a coarser or finer partition
    would prune a different set of nodes.
    """
    rng = random.Random(151)
    products = []
    for name in ("negate_each", "reverse", "min_pair", "keep_below", "drop_last"):
        task = build_task(BY_NAME[name], draw_task(BY_NAME[name], rng, 4, held_out=6))
        root = tuple(parse_stack(text, basis=BASIS) for text in task.inputs)
        products.append(root)
        # Most ops refuse most states, so walk breadth-first from the root
        # rather than following one chain: a chain dies at the first refusal
        # and collects almost nothing.
        frontier = [root]
        for _ in range(4):
            nxt = []
            for product in frontier:
                for op in OPS:
                    moved, _spent, _stepped = step_all_quiet(product, op)
                    if moved is not None:
                        products.append(moved)
                        nxt.append(moved)
            rng.shuffle(nxt)
            frontier = nxt[:12]
    assert len(products) > 200, len(products)

    by_key = {key_of(p) for p in products}
    # `Product` is a tuple of tuples of frozen values, so it is hashable and a
    # set of products is exactly the `==` partition.
    by_eq = set(products)
    assert len(by_eq) == len(by_key)

    for left in products[:120]:
        for right in products[:120]:
            assert (left == right) is (key_of(left) == key_of(right))


# The hand-picked pairs above are sixteen values. The claim is about every
# value, so here Hypothesis generates them: `VALUES` is a recipe for a random
# value, a test marked `@given` runs on a hundred draws from its recipes, and
# a draw that fails is shrunk to the smallest one that still fails before it
# is reported.

ATOMS = st.one_of(
    # Small ints are what stacks hold. The last kind is wider than a machine
    # word, where a float or a fixed-width field would lose it.
    st.one_of(
        st.integers(-9, 9), st.integers(), st.integers().map(lambda n: n << 512)
    ).map(Int),
    st.booleans().map(Bool),
    st.one_of(st.sampled_from(OP_NAMES), st.text()).map(Sym),
    st.just(Mark()),
)
# A value is an atom or a list of values: `recursive` nests the second inside
# itself, to a random depth, until a value holds about `max_leaves` atoms.
VALUES = st.recursive(
    ATOMS,
    lambda inner: st.lists(inner, max_size=5).map(lambda items: Lst(tuple(items))),
    max_leaves=20,
)
EMPTY = (Int(0), Bool(False), Sym(""), Lst(()))


def lookalikes(value):
    """Values a careless `==` would take for ``value``.

    Spelled the same (`1` and the symbol `1`, `nil` and the symbol `nil`),
    equal as plain Python (`True == 1`), empty alike, the same number in a
    narrower type, or the same items grouped differently. Nothing here asks `==`
    or `value_key` whether a lookalike really differs: the generator must not
    lean on the code under test. Some do not differ (a reversed palindrome),
    and that pair is as good a test as any other.
    """
    alike = [Lst((value,)), *EMPTY]
    # An int past 4,300 digits has no spelling: CPython refuses to print it.
    with contextlib.suppress(ValueError):
        alike.append(Sym(format_value(value)))
    if isinstance(value, Int):
        # 10**400 is lost on any fixed width, binary or decimal, and 2**61 - 1
        # is the modulus of CPython's hash of an int.
        n = value.value
        alike += [Bool(bool(n)), Int(-n), Int(n + 1)]
        alike += [Int(n + 10**400), Int(n + 2**61 - 1)]
    elif isinstance(value, Bool):
        alike += [Int(int(value.value)), Bool(not value.value)]
    elif isinstance(value, Sym):
        name = value.name
        alike += [Sym(name + " "), Sym(name + "\0"), Sym(name.swapcase())]
    elif isinstance(value, Lst):
        items = value.items
        # Each item's own items, or the item if it is an atom: spliced, every
        # inner list is opened; fused, two neighbours become one list, which
        # moves a list boundary and nothing else.
        parts = [getattr(item, "items", (item,)) for item in items]
        spliced = Lst(tuple(i for part in parts for i in part))
        alike += [Lst(items[::-1]), Lst(items[1:]), Lst(items * 2), spliced]
        alike += [
            Lst((*items[:at], Lst(parts[at] + parts[at + 1]), *items[at + 2 :]))
            for at in range(len(items) - 1)
        ]
    return alike


def near_misses(value):
    """``value`` with one node swapped for a lookalike: every node, every one."""
    yield from lookalikes(value)
    if isinstance(value, Lst):
        for at, item in enumerate(value.items):
            for swapped in near_misses(item):
                yield Lst((*value.items[:at], swapped, *value.items[at + 1 :]))


def rebuilt(value):
    """An equal value built from scratch, sharing no node with ``value``.

    Nor an int or str, where CPython will make a second one. `==` on a tuple
    takes `is` as equal without asking, which would hide a broken `==`. And a
    value that holds one object twice must equal one that holds two alike:
    `dup` makes the first, and a key that writes the repeat as a reference
    back to the original, as `pickle` does, would tell them apart.
    """
    if isinstance(value, Lst):
        return Lst(tuple(rebuilt(item) for item in value.items))
    if isinstance(value, Sym):
        return Sym((" " + value.name)[1:])
    if isinstance(value, Int):
        return Int(value.value + 0)
    return Bool(value.value) if isinstance(value, Bool) else Mark()


def plain_key(value):
    """The key as `value_key` documents it, written out the obvious way."""
    if isinstance(value, Lst):
        return ("list", tuple(plain_key(item) for item in value.items))
    if isinstance(value, Mark):
        return ("mark",)
    if isinstance(value, Sym):
        return ("sym", value.name)
    return ("bool" if isinstance(value, Bool) else "int", value.value)


PLACES = ("as is", "after 41 items and before 11 more", "40 lists down")


def placed(value):
    """``value`` in each of `PLACES`.

    Two values are the same exactly when they are the same in any of them,
    unless the key or `==` stops looking after so many items or levels, or
    looks only at the ends of a long list.
    """
    deep = value
    for _ in range(40):
        deep = Lst((deep,))
    return value, Lst((*[Mark()] * 41, value, *[Mark()] * 11)), deep


def shown(*values):
    """The values, for a failure message."""
    with contextlib.suppress(ValueError):
        return " vs ".join(map(repr, values))
    return "values with an int too long to print"


def agree(left, right):
    """In every place the keys are the documented ones, and `==`, in either
    order, holds exactly when they match; hashes follow."""
    for place, here, there in zip(PLACES, placed(left), placed(right), strict=True):
        keys = value_key(here), value_key(there)
        assert keys[0] == plain_key(here), f"key, {place}: {shown(left)}"
        assert keys[1] == plain_key(there), f"key, {place}: {shown(right)}"
        same_key = keys[0] == keys[1]
        assert (here == there) is same_key, f"==, {place}: {shown(left, right)}"
        assert (there == here) is same_key, f"==, {place}: {shown(right, left)}"
        if same_key:
            assert hash(here) == hash(there), f"hash, {place}: {shown(left, right)}"


# No time limit per example: one would only fail this on a busy machine. The
# pinned example is an int too long to print, which beam states reach (#208)
# and the recipe above does not.
@settings(deadline=None)
@example(Lst((Int(10**5000), Sym("mul"))), Int(-(10**5000)))
@given(VALUES, VALUES)
def test_equality_and_value_key_agree_on_generated_values(left, unrelated):
    """Each generated value against an unrelated one, a rebuilt one, and its
    near misses.

    Two independent draws are equal now and then (Hypothesis favours small
    values) but almost never a near miss of each other, so alone they find
    few of the ways the claim can fail.
    """
    for right in (unrelated, rebuilt(left), *near_misses(left)):
        agree(left, right)
    # What `dup` leaves, one object held twice, against two built alike.
    agree(Lst((left, left)), Lst((rebuilt(left), rebuilt(left))))


class _Deterministic:
    """A scorer with no model: seeded logits, reproducible across processes.

    `beam_solve` only needs `log_probs(blocks, legal)`, so a checkpoint is not
    required to compare two search implementations step for step.
    """

    def __init__(self, seed: int = 0):
        self.seed = seed

    def log_probs(self, blocks, legal):
        rng = np.random.default_rng(self.seed + len(blocks))
        raw = rng.standard_normal((len(blocks), len(OP_NAMES)))
        masked = np.where(legal, raw, -np.inf)
        shifted = masked - masked.max(axis=1, keepdims=True)
        exp = np.exp(np.where(np.isfinite(shifted), shifted, -np.inf))
        with np.errstate(divide="ignore"):  # an illegal op is -inf by design
            return np.log(exp / exp.sum(axis=1, keepdims=True))


def test_the_collector_is_restored_after_a_search():
    task = build_task(
        BY_NAME["negate_each"],
        draw_task(BY_NAME["negate_each"], random.Random(3), 4, 6),
    )
    was_enabled = gc.isenabled()
    beam_solve(task, _Deterministic(), beam_width=4, max_depth=3)
    assert gc.isenabled() is was_enabled


def test_a_search_is_reproducible_under_a_fixed_scorer():
    """Guards the differential harness itself: the search is a pure function."""
    rng = random.Random(9)
    task = build_task(BY_NAME["reverse"], draw_task(BY_NAME["reverse"], rng, 4, 6))
    first = beam_solve(task, _Deterministic(5), beam_width=8, max_depth=6)
    second = beam_solve(task, _Deterministic(5), beam_width=8, max_depth=6)
    for field in (
        "program",
        "termination",
        "executions",
        "fuel",
        "expansions",
        "depth",
    ):
        assert getattr(first, field) == getattr(second, field), field
