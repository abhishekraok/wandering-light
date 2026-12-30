"""Recover fixed per-call operation counts from aggregate measurements."""

from collections import Counter, defaultdict


def _counts(row):
    if any(type(n) is not int or n < 0 for n in row.values()):
        raise ValueError("expected nonnegative integer counts")
    return +Counter(row)  # Omitted and explicitly zero counts are equivalent.


def _total(calls, bounds):
    result = Counter()
    for name, count in calls.items():
        for op, amount in bounds[name].items():
            result[op] += count * amount
    return result


def recover_counts(batches, *, nonempty=True):
    """Infer a function's operation counts when integer bounds determine them.

    Each batch is a pair (calls, operations) of count mappings. A call to a
    given function must always add the same counts. Every operation must be
    accounted for by a call. Set nonempty=False if a call can do no work.
    Unobserved or ambiguous functions are omitted. With consistent input
    every reported count is forced, though some forced counts may be missed.
    A detected contradiction raises ValueError. Other contradictions can
    go undetected.
    """
    rows = []
    uses = defaultdict(set)
    upper = {}
    for usage, totals in batches:
        calls, operations = _counts(usage), _counts(totals)
        for name, count in calls.items():
            uses[name].add(len(rows))
            # An operation absent from any batch using this name is impossible.
            available = Counter({op: n // count for op, n in operations.items()})
            if name in upper:
                upper[name] &= available
            else:
                upper[name] = +available
        rows.append((calls, operations))

    lower = {name: Counter() for name in upper}
    pending = set(range(len(rows)))
    while pending:
        calls, operations = rows[pending.pop()]
        least = _total(calls, lower)
        most = _total(calls, upper)
        if not least <= operations <= most:
            raise ValueError("incompatible totals")

        for name, count in calls.items():
            lo, hi = lower[name], upper[name]
            changed = False
            for op in list(hi):
                # Even if all other calls achieve their upper bounds, this
                # one must supply the remainder. Reverse for its upper bound.
                low = hi[op] - (most[op] - operations[op]) // count
                high = lo[op] + (operations[op] - least[op]) // count
                if low > high:
                    raise ValueError("incompatible integer counts")
                if low > lo[op]:
                    lo[op] = low
                    changed = True
                if high < hi[op]:
                    hi[op] = high
                    changed = True
                    if not high:
                        del hi[op]
            if nonempty and not hi:
                raise ValueError("function cannot do any work")
            if nonempty and len(hi) == 1 and not lo:
                lo[next(iter(hi))] = 1
                changed = True
            if changed:
                pending.update(uses[name])

    return {name: dict(lo) for name, lo in lower.items() if lo == upper[name]}
