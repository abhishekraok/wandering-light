"""Combine learned streaming programs on disjoint sets of input symbols."""

from random import Random

from .prefix_updates import PrefixUpdate, _partner

_SELECTORS = ("input/max", "input/min", "first", "last")


def _equivalent(op, other, values):
    """Agreement on all streams over a nonempty table of singleton answers."""
    if op == other:
        return True
    if op in _SELECTORS and other in _SELECTORS:
        # Some ordering of two differently valued symbols separates any pair.
        first = next(iter(values))
        return all(v == first for v in values)
    if op in _SELECTORS or other in _SELECTORS:
        # Repeat a symbol. Accumulation must be invisible.
        return not any(values)
    # The only remaining case is forward vs backward concatenation.
    # Pairwise commutation allows any permutation via adjacent swaps.
    return all(a + b == b + a for a in values for b in values)


def _cross_checks(left, right, values, seed):
    rng = Random(seed)
    partners = {}
    for domain, other in ((left, right), (right, left)):
        choices = sorted(other)
        for a in sorted(domain):
            partners[a] = _partner(a, rng.sample(choices, len(choices)), values)
    for a in sorted(values):
        b = partners[a]
        yield a, b
        yield (b,) * 16 + (a,) * 16


def merge_updates(
    left: PrefixUpdate, right: PrefixUpdate, ask, *, seed=0
) -> PrefixUpdate | None:
    """Preserve both programs on their own inputs, then check mixed inputs.

    Supply nonempty, disjoint alphabets with a common total order. As in
    PrefixPlan.learn, ask receives a batch of histories and returns their
    final answers. Decline incompatible or ambiguous merges without asking.
    A failed check also returns None. A pass gives finite evidence only.
    """
    if (
        not left.values
        or not right.values
        or not left.values.keys().isdisjoint(right.values)
    ):
        raise ValueError("Expected nonempty, disjoint alphabets")
    values = left.values | right.values
    kind = type(next(iter(values.values())))
    if kind not in (int, tuple) or any(type(v) is not kind for v in values.values()):
        return None
    ops = _SELECTORS + (("sum",) if kind is int else ("join", "back"))
    if left.operation not in ops or right.operation not in ops:
        return None
    choices = [
        op
        for op in ops
        if all(
            _equivalent(op, rule.operation, rule.values.values())
            for rule in (left, right)
        )
    ]
    if not choices or any(
        not _equivalent(choices[0], op, values.values()) for op in choices[1:]
    ):
        return None
    rule = PrefixUpdate(choices[0], values)
    checks = list(_cross_checks(left.values, right.values, values, seed))
    for h, answer in zip(checks, ask(checks), strict=True):
        if type(answer) is not kind or rule._known_final(h) != answer:
            return None
    return rule
