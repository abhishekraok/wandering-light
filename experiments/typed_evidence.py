"""Learn which calls require at least one more step from exact item responses.

Use the same deterministic, itemwise vocabulary while collecting and using
these observations. A mismatch changes priority only. It never skips a call.
"""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import count
from operator import itemgetter

SIMPLE = (int, bool, str, bytes)


@dataclass
class ItemHistory:
    """Successful forward calls, including calls on unsuccessful paths."""

    responses: dict = field(default_factory=dict)

    def observe(self, op, x, y):
        a, b = x.item_type, y.item_type
        if a in SIMPLE and b in SIMPLE:
            table = self.responses.setdefault((a, b, op.name), {})
            for u, v in zip(x.items, y.items, strict=True):
                if type(u) is a and type(v) is b:
                    table[u] = v

    def merge(self, other):
        """Combine independent workers before building the lookup table."""
        for key, values in other.responses.items():
            self.responses.setdefault(key, {}).update(values)

    def compile(self):
        """Index the actions known to accept each item and those matching a goal."""
        result = {}
        for (source, target, name), values in self.responses.items():
            table = result.setdefault(target, {}).setdefault(source, {})
            for u, v in values.items():
                known, matches = table.setdefault(u, (set(), {}))
                known.add(name)
                matches.setdefault(v, set()).add(name)
        return result


class DelayedQueue:
    """Postpone a call by the cheapest nonempty continuation from the goal type.

    Only look up a state's items once its cheapest calls are due. Use insertion
    order for ties, including ties with previously postponed calls. A cheaper
    arrival can now come later, so keep the best cost and ignore stale entries.
    """

    def __init__(self, rules, goal, table):
        self.rules = rules
        self.goal = goal
        self.extra = min((p for p, _ in rules.get(goal.item_type, ())), default=0)
        self.memory = table.get(goal.item_type, {}) if self.extra else {}
        self.queue = defaultdict(list)
        self.serial = count()
        self.best = {}

    def _mismatches(self, x):
        denied = set()
        memory = self.memory.get(x.item_type)
        if memory:
            for u, v in zip(x.items, self.goal.items, strict=False):
                if type(u) is not x.item_type or type(v) is not self.goal.item_type:
                    continue
                past = memory.get(u)
                if past:
                    known, matches = past
                    denied.update(known - matches[v] if v in matches else known)
        return denied

    def schedule(self, x, path, paid, key, arrival=None):
        self.best[key] = paid
        groups = self.rules.get(x.item_type)
        if groups:
            fee = paid + groups[0][0]
            self.queue[fee].append(
                (next(self.serial), x, path, None, paid, key, arrival)
            )

    def _activate(self, order, x, path, paid, key, arrival):
        denied = self._mismatches(x)
        for cost, ops in self.rules[x.item_type]:
            if not denied or len(ops) == 1:
                fee = paid + cost + (self.extra if ops[0][0].name in denied else 0)
                self.queue[fee].append((order, x, path, ops, paid, key, arrival))
                continue
            now, later = [], []
            for option in ops:
                (later if option[0].name in denied else now).append(option)
            if now:
                self.queue[paid + cost].append(
                    (order, x, path, now, paid, key, arrival)
                )
            if later:
                self.queue[paid + cost + self.extra].append(
                    (order, x, path, later, paid, key, arrival)
                )

    def due(self):
        fee = min(self.queue)
        for row in self.queue.pop(fee):
            order, x, path, ops, paid, key, arrival = row
            if ops is not None:
                self.queue[fee].append(row)
            elif self.best[key] == paid:
                self._activate(order, x, path, paid, key, arrival)
        ready = self.queue.pop(fee, [])
        ready.sort(key=itemgetter(0))
        for _, x, path, ops, paid, key, arrival in ready:
            if self.best[key] == paid:
                yield x, path, ops, paid, key, arrival
