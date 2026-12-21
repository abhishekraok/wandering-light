"""Order unary function chains by action price on wl-core-v1.

The search queue contains *pending calls*. Scheduling a call is cheap.
Executing it costs one unit of the budget, including calls that raise.
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from itertools import count
from math import inf

import numpy as np

from experiments.relational_features import relations
from wandering_light.executor import Executor
from wandering_light.typed_list import _canonical_value


def _leaves(a):
    if isinstance(a, (bytes, bytearray, str, tuple, list, dict, set, range)):
        seq = a.items() if isinstance(a, dict) else a
        return tuple(_canonical_value(x) for x in seq), 1
    return (_canonical_value(a),), 0


class TypedSearch:
    def __init__(self, functions):
        self.executor = Executor(functions)
        self.edges = [
            (fn.input_type_cls(), fn.output_type_cls(), fn)
            for fn in self.executor.available_functions
        ]
        self.types = sorted({typ for a, b, _ in self.edges for typ in (a, b)}, key=str)
        self.names = [f.name for _, _, f in self.edges]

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

    def solve(self, start, goal, rules, limit):
        """Return the first minimum-price answer and the number of calls made."""
        if start == goal:
            return (), 0
        queue = defaultdict(list)

        def schedule(x, path, paid):
            for remaining, ops in rules.get(x.item_type, ()):
                queue[paid + remaining].append((x, path, ops, paid))

        seen = {start.search_key()}
        schedule(start, (), 0)
        used = 0
        while queue:
            for x, path, ops, paid in queue.pop(min(queue)):
                for op, price in ops:
                    if used >= limit:
                        return None, used
                    used += 1
                    try:
                        y = self.executor.execute(op, x)
                    except (
                        ArithmeticError,
                        IndexError,
                        KeyError,
                        ValueError,
                        TypeError,
                    ):
                        continue
                    if y == goal:
                        return (*path, op.name), used
                    # The type bound is consistent, so a later visit to
                    # the same state can never have a lower path cost.
                    key = y.search_key()
                    if key not in seen:
                        seen.add(key)
                        schedule(y, (*path, op.name), paid + price)
        return None, used
