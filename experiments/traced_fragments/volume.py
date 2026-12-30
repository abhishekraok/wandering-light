"""Estimate changes in forward search effort for a known solution tree."""

from __future__ import annotations

from functools import cache

import numpy as np

from .compare import fragment_tree
from .library import _inline, _instantiations, learned_words


def growth(prices, arities, multiplicities=1):
    """Return slope t and intercept log Z for each row of integer prices.

    t*C + log Z bounds log(number of ordered untyped trees of cost <= C).
    Each column is a symbol of arity 0, 1 or 2. Multiplicities broadcast to
    the price matrix, e.g. a different number of free variables in each row.

    Weight a symbol of cost p by exp(-t*p). With V, U and B the total weights
    at each arity, the sum over trees satisfies Z = V + U*Z + B*Z**2. At the
    critical t, U + 2*sqrt(V*B) = 1 and Z = sqrt(V/B). Every tree counted
    contributes at least exp(-t*C).
    """
    prices = np.asarray(prices, dtype=float)
    arities = np.asarray(arities)
    counts = np.broadcast_to(np.asarray(multiplicities, dtype=float), prices.shape)
    if (
        prices.ndim != 2
        or arities.shape != prices.shape[1:]
        or not np.isin(arities, [0, 1, 2]).all()
    ):
        raise ValueError("expected a price matrix and one arity 0, 1 or 2 per column")
    for values, minimum in [(prices, 1), (counts, 0)]:
        if not (
            np.isfinite(values) & (values >= minimum) & (values == np.floor(values))
        ).all():
            raise ValueError(
                "expected positive integer costs and nonnegative integer multiplicities"
            )

    # Collapse equally priced symbols before the repeated evaluations.
    def table(degree):
        mask = arities == degree
        subset = prices[:, mask]
        levels, ids = np.unique(subset, return_inverse=True)
        hist = counts[:, mask]
        if len(levels) < subset.shape[1]:
            compact = np.zeros((len(prices), len(levels)))
            np.add.at(
                compact,
                (np.arange(len(prices))[:, None], ids.reshape(subset.shape)),
                hist,
            )
            hist = compact
        else:
            levels = subset
        if degree != 1 and not hist.any(axis=1).all():
            raise ValueError(
                "each grammar needs at least one leaf and one binary symbol"
            )
        with np.errstate(divide="ignore"):
            return levels, np.log(hist)

    tables = [table(k) for k in range(3)]
    # The critical expression lies between 2 exp(-t max_price) and
    # sum(counts) exp(-t min_price). Bisect in log t to handle wide prices.
    low = np.log(np.log(2)) - np.log(prices.max(axis=1))
    high = np.log(np.log(counts.sum(axis=1))) - np.log(prices.min(axis=1))
    for _ in range(48):
        mid = (low + high) / 2
        t = np.exp(mid)
        v, u, b = (
            np.logaddexp.reduce(mass - t[:, None] * p, axis=1) for p, mass in tables
        )
        small = np.logaddexp(u, np.log(2) + (v + b) / 2) > 0
        low, high = np.where(small, mid, low), np.where(small, high, mid)
    return t, (v - b) / 2


_READ = 3


def _pattern(node):
    return tuple(map(_pattern, node)) if isinstance(node, (list, tuple)) else node


def _cheapest(tree, words, rates, names):
    """Minimize the cost of the canonical tree, charging tied arguments once."""

    @cache
    def cost(node):
        name = node[0]
        if name == "copy":
            return _READ
        best = rates[name] + sum(map(cost, node[1:]))
        if not names:
            return best
        for key, bindings in _instantiations(node, words):
            if key in names:
                best = min(best, rates[names[key]] + sum(map(cost, bindings)))
        return best

    result = cost(tree)
    cost.cache_clear()
    return result


def forecast(paths, attempts, inputs, words, old, new, *, source=(), target=()):
    """Predict log forward attempts on a new policy from positive observed attempts.

    Supply successful postfix action paths, input counts, the common base words
    and two price matrices in vocabulary order (base then learned words).
    source and target hold the respective learned entries as in policy metadata.
    Recode the expanded tree using target calls. The factor 1/2 is empirical.
    """
    original = {w.name: w for w in [*words, *learned_words(source)]}
    definitions = {e["word"][0]: e["pattern"] for e in source}
    base = {w.name: w for w in words}
    names = {(_pattern(e["pattern"]), e["word"][1]): e["word"][0] for e in target}
    updated = {w.name: w for w in [*words, *learned_words(target)]}
    before, after = [], []
    for path, left, right in zip(paths, old, new, strict=True):
        rates = dict(zip(original, left, strict=True))
        before.append(sum(_READ if a.startswith("copy-") else rates[a] for a in path))
        flat = _inline(path, original, definitions)
        tree = fragment_tree(flat, base)
        if tree is None:
            raise ValueError("expected a single valid expression per path")
        prices = dict(zip(updated, right, strict=True))
        after.append(_cheapest(tree, base, prices, names))

    def bound(vocab, prices, costs):
        p = np.column_stack((prices, np.full(len(costs), _READ)))
        counts = np.ones_like(p, dtype=float)
        counts[:, -1] = inputs
        t, intercept = growth(p, [*(len(w.args) for w in vocab), 0], counts)
        return t * costs + intercept

    attempts = np.asarray(attempts, dtype=float)
    if (
        attempts.shape != (len(before),)
        or not (np.isfinite(attempts) & (attempts > 0)).all()
    ):
        raise ValueError("expected positive reference efforts, one per path")
    delta = bound(updated.values(), new, after) - bound(original.values(), old, before)
    return np.maximum(0, np.log(attempts) + delta / 2)
