"""Order unary function chains by action price on wl-core-v1.

The search queue contains *pending calls*. Scheduling a call is cheap.
Executing it costs one unit of the budget, including calls that raise.
"""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import count
from math import inf

import numpy as np

from experiments.relational_features import relations
from experiments.typed_evidence import SIMPLE, DelayedQueue, ItemHistory
from wandering_light.executor import Executor
from wandering_light.typed_list import _canonical_value


def _leaves(a):
    if isinstance(a, (bytes, bytearray, str, tuple, list, dict, set, range)):
        seq = a.items() if isinstance(a, dict) else a
        return tuple(_canonical_value(x) for x in seq), 1
    return (_canonical_value(a),), 0


FAILED = (ArithmeticError, IndexError, KeyError, ValueError, TypeError)


@dataclass
class Cycles:
    """Two-step paths observed in forward search, including unsuccessful trials."""

    trials: Counter = field(default_factory=Counter)
    returns: Counter = field(default_factory=Counter)

    def inverses(self, minimum=0.2):
        """Best reverse proposal per action, with two extra misses for smoothing."""
        best = {}
        for (first, second), tried in self.trials.items():
            hits = self.returns[first, second]
            score = hits / (tried + 2)
            if hits >= 2 and score >= minimum:
                rank = (score, hits, -second)
                if first not in best or rank > best[first]:
                    best[first] = rank
        return {op: -best[op][2] for op in sorted(best)}


def _lost_difference(state, labels):
    """A deterministic continuation cannot split equal items again."""
    # Keep signed zero, order-sensitive containers and subclasses out of this check.
    seen = {}
    for value, target in zip(state.items, labels, strict=False):
        if type(value) is state.item_type and seen.setdefault(value, target) != target:
            return True
    return False


class TypedSearch:
    def __init__(self, functions):
        self.executor = Executor(functions)
        self.edges = [
            (fn.input_type_cls(), fn.output_type_cls(), fn)
            for fn in self.executor.available_functions
        ]
        self.types = sorted({typ for a, b, _ in self.edges for typ in (a, b)}, key=str)
        self.names = [f.name for _, _, f in self.edges]
        self.index = {name: i for i, name in enumerate(self.names)}

    def features(self, start, goal, *, relational=False):
        """One-hot types, optionally followed by relations between examples."""
        types = np.array(
            [x.item_type is t for x in (start, goal) for t in self.types], dtype=float
        )

        if not relational:
            return types
        row = relations(
            ([_leaves(x)], _leaves(y))
            for x, y in zip(start.items, goal.items, strict=True)
        )
        if row is None:
            raise ValueError("expected at least one input and target")
        return np.concatenate((types, row))

    def _bounds(self, goal_type, costs):
        """Solve the relaxed problem where only the type must be right."""
        incoming = defaultdict(list)
        for (source, target, _), cost in zip(self.edges, costs, strict=True):
            incoming[target].append((source, cost))
        h = {goal_type: 0}
        serial = count()
        queue = [(0, next(serial), goal_type)]
        while queue:
            distance, _, target = heapq.heappop(queue)
            if distance != h[target]:
                continue
            for source, cost in incoming[target]:
                new = distance + cost
                if new < h.get(source, inf):
                    h[source] = new
                    heapq.heappush(queue, (new, next(serial), source))
        return h

    def rules(self, goal_type, costs, *, bound=True):
        """Group compatible actions with equal priority in vocabulary order."""
        if any(c <= 0 for c in costs):
            raise ValueError("expected positive prices")
        h = self._bounds(goal_type, costs) if bound else dict.fromkeys(self.types, 0)
        groups = defaultdict(lambda: defaultdict(list))
        for (source, target, fn), cost in zip(self.edges, costs, strict=True):
            if target in h:
                groups[source][cost + h[target]].append((fn, cost))
        return {key: sorted(by_price.items()) for key, by_price in groups.items()}

    def _suffixes(self, start_key, goal, costs, recipes, cap, steps):
        """Try learned predecessors from the goal. Only forward replay can add a link."""
        incoming = defaultdict(list)
        for a, b in recipes.items():
            source, target, _ = self.edges[a]
            if self.edges[b][:2] != (target, source):
                raise ValueError("incompatible reverse proposal")
            incoming[target].append((costs[a], costs[b], a, b))
        for row in incoming.values():
            row.sort()

        queue = []
        serial = count()

        def schedule(y, key, path, paid, it):
            option = next(it, None)
            if option is not None:
                heapq.heappush(
                    queue,
                    (
                        paid + option[0],
                        len(path) + 1,
                        next(serial),
                        y,
                        key,
                        path,
                        paid,
                        it,
                        option,
                    ),
                )

        target = goal.search_key()
        schedule(goal, target, (), 0, iter(incoming[goal.item_type]))
        labels = {target: [(0, 0)]}
        suffixes = {}
        calls = 0
        while queue and calls + 2 <= cap:
            cost, depth, _, y, key, path, paid, it, (_, _, a, b) = heapq.heappop(queue)
            schedule(y, key, path, paid, it)
            try:
                calls += 1
                x = self.executor.execute(self.edges[b][2], y)
                calls += 1
                if self.executor.execute(self.edges[a][2], x).search_key() != key:
                    continue
            except FAILED:
                continue
            prev = x.search_key()
            known = labels.setdefault(prev, [])
            # A shallower but more expensive route can still have depth to spare.
            if any(d <= depth and c <= cost for d, c in known):
                continue
            known.append((depth, cost))
            suffix = (self.names[a], *path)
            suffixes.setdefault(prev, suffix)
            if prev == start_key:
                break
            if depth < steps:
                schedule(x, prev, suffix, cost, iter(incoming[x.item_type]))
        return suffixes, calls

    def solve(
        self,
        start,
        goal,
        rules,
        limit,
        *,
        observe=None,
        prune_conflicts=False,
        collect: ItemHistory | None = None,
        delays=None,
        inverses=None,
        costs=None,
        reverse_cap=128,
        steps=8,
    ):
        """Return the first answer and primitive call count, including failed calls.

        Ordinary forward search minimizes price. With optional backward links,
        return the first verified join. Both directions and the final
        suffix replay share the same call limit.
        Indices in Cycles and inverses refer to this solver's function order.

        Set prune_conflicts for pure itemwise functions to stop extending
        paths that give identical items where the requested answers differ.
        The failed call still counts. Operands with nontrivial equality are
        left alone.

        For the same pure vocabulary, collect item responses on earlier
        requests and pass history.compile() as delays on later requests.
        Delay uses a lower bound on the extra steps of a known mismatch
        with type bounds enabled. With unbounded rules it is a heuristic.
        """
        target = goal.canonical_key()
        labels = tuple(map(_canonical_value, goal.items)) if prune_conflicts else ()
        if start.canonical_key() == target:
            return (), 0
        initial = start.search_key()
        suffixes = {}
        used = 0
        execute = self.executor.execute

        def verified(state, suffix):
            # A search key can collapse a distinction a function observes,
            # e.g. dictionary insertion order. Replay on the actual prefix.
            nonlocal used
            if used + len(suffix) > limit:
                return False
            try:
                for name in suffix:
                    used += 1
                    state = execute(self.edges[self.index[name]][2], state)
            except FAILED:
                return False
            return state == goal

        if inverses and steps > 0 and reverse_cap >= 2:
            if costs is None:
                raise ValueError("inverse proposals need action costs")
            suffixes, used = self._suffixes(
                initial, goal, costs, inverses, min(limit, reverse_cap), steps
            )
            if initial in suffixes and verified(start, suffixes[initial]):
                return suffixes[initial], used
        deferred = DelayedQueue(rules, goal, delays) if delays else None
        if deferred is None:
            queue = defaultdict(list)
            seen = {initial}

            def schedule(x, path, paid, key, arrival=None):
                for remaining, ops in rules.get(x.item_type, ()):
                    queue[paid + remaining].append((x, path, ops, paid, key, arrival))

        else:
            queue = deferred.queue
            schedule = deferred.schedule

        schedule(start, (), 0, initial)
        while queue:
            ready = deferred.due() if deferred else queue.pop(min(queue))
            for x, path, ops, paid, key, arrival in ready:
                for op, price in ops:
                    if used >= limit:
                        return None, used
                    used += 1
                    if arrival is not None:
                        first, parent = arrival
                        pair = first, self.index[op.name]
                        observe.trials[pair] += 1
                    try:
                        y = execute(op, x)
                    except FAILED:
                        continue
                    if collect is not None:
                        collect.observe(op, x, y)
                    next_key = None
                    if arrival is not None:
                        next_key = y.search_key()
                        if next_key == parent:
                            observe.returns[pair] += 1
                    if labels and y.item_type in SIMPLE and _lost_difference(y, labels):
                        continue
                    if y.item_type is goal.item_type and y.canonical_key() == target:
                        return (*path, op.name), used
                    if next_key is None:
                        next_key = y.search_key()
                    new_cost = paid + price
                    if deferred is None:
                        # The ordinary type bound is consistent. First visit wins.
                        if next_key in seen:
                            continue
                        seen.add(next_key)
                    elif new_cost >= deferred.best.get(next_key, inf):
                        continue
                    prefix = (*path, op.name)
                    if (
                        suffixes
                        and (tail := suffixes.get(next_key))
                        and verified(y, tail)
                    ):
                        return (*prefix, *tail), used
                    edge = (self.index[op.name], key) if observe is not None else None
                    schedule(y, prefix, new_cost, next_key, edge)
        return None, used
