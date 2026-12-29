"""Learn finite control for updating an integer or a tuple after each new symbol.

Histories can have very different answers yet require exactly the same future
edits. Split them only when a query reveals a difference. A fit on finitely
many examples can still be wrong elsewhere.
"""

from collections.abc import Sequence
from dataclasses import dataclass


def _difference(old, new, reverse):
    if type(old) is int:
        return new - old
    if reverse:
        old, new = old[::-1], new[::-1]
    i = 0
    while i < min(len(old), len(new)) and old[i] == new[i]:
        i += 1
    return old[i:], new[i:]


def _apply(value, edit, reverse):
    if type(value) is int:
        return value + edit
    if reverse:
        value = value[::-1]
    remove, add = edit
    if remove:
        if value[-len(remove) :] != remove:
            return None
        value = value[: -len(remove)]
    value += add
    return value[::-1] if reverse else value


@dataclass(frozen=True)
class EditMachine:
    """A state selects an edit and the next state for each symbol.

    A cursor holds (answer, state index). Each state is named by the history
    that first reached it. Suffixes are the queries that separated states.
    """

    initial: dict
    transitions: dict
    representatives: tuple[tuple, ...]
    suffixes: tuple[tuple, ...]
    reverse: bool

    def start(self, symbol):
        return self.initial.get(symbol)

    def step(self, cursor, symbol):
        """Return None on an unknown symbol, failed edit or earlier refusal."""
        if cursor is None:
            return None
        value, index = cursor
        edge = self.transitions.get((index, symbol))
        if edge is None:
            return None
        edit, dest = edge
        answer = _apply(value, edit, self.reverse)
        return None if answer is None else (answer, dest)

    def run(self, symbols):
        """Return every nonempty prefix answer in order, or None on refusal."""
        it = iter(symbols)
        try:
            cursor = self.start(next(it))
        except StopIteration:
            return ()
        if cursor is None:
            return None
        results = [cursor[0]]
        for symbol in it:
            cursor = self.step(cursor, symbol)
            if cursor is None:
                return None
            results.append(cursor[0])
        return tuple(results)


class _LimitError(Exception):
    pass


class _MissingError(Exception):
    pass


class _Trial:
    def __init__(self, ask, symbols, reverse, limit, max_queries):
        self.ask = ask
        self.symbols = symbols
        self.reverse = reverse
        self.limit = limit
        self.max_queries = max_queries
        self.answers = {}
        self.reps = []
        self.tests = []

    def fill(self, histories):
        pending = dict.fromkeys(h for h in histories if h not in self.answers)
        if pending:
            if (
                self.max_queries is not None
                and len(self.answers) + len(pending) > self.max_queries
            ):
                raise _LimitError
            self.answers.update(self.ask(pending))

    def edit(self, h, s):
        return _difference(self.answers[h], self.answers[h + s], self.reverse)

    def build(self):
        # One row describes how the answer changes after each known suffix.
        def prepare(histories):
            self.fill(h + s for h in histories for s in ((), *self.tests))

        def row(h):
            return tuple(self.edit(h, s) for s in self.tests)

        prepare(self.reps)
        states = {row(r): i for i, r in enumerate(self.reps)}

        def state(h):
            key = row(h)
            if key not in states:
                if len(states) >= self.limit:
                    raise _LimitError
                states[key] = len(self.reps)
                self.reps.append(h)
            return states[key]

        prepare((a,) for a in self.symbols)
        initial = {a: (self.answers[a,], state((a,))) for a in self.symbols}
        edges = {}
        # New representatives appended by state() are visited in the same pass.
        for i, r in enumerate(self.reps):
            prepare((*r, a) for a in self.symbols)
            for a in self.symbols:
                edges[i, a] = self.edit(r, (a,)), state((*r, a))
        return EditMachine(
            initial, edges, tuple(self.reps), tuple(self.tests), self.reverse
        )

    def split(self, machine, word):
        # A later edit may cancel an earlier error. Locate the first bad prefix.
        self.fill(word[:i] for i in range(1, len(word) + 1))
        cursor = machine.start(word[0])
        path = [((word[0],), self.reps[cursor[1]])]
        for j, a in enumerate(word[1:], 2):
            arrival = (*self.reps[cursor[1]], a)
            cursor = machine.step(cursor, a)
            if cursor is None or cursor[0] != self.answers[word[:j]]:
                word = word[:j]
                break
            path.append((arrival, self.reps[cursor[1]]))

        # If every merge preserved the edit for the remaining suffix,
        # composing the edits along this path would give the teacher's answer.
        for i in range(len(path), 0, -1):
            arrival, rep = path[i - 1]
            if arrival == rep:
                continue
            suffix = word[i:]
            self.fill([rep + suffix, arrival + suffix])
            if self.edit(rep, suffix) != self.edit(arrival, suffix):
                self.tests.append(suffix)
                self.reps.append(arrival)
                return
        raise AssertionError("no distinction found for a failed prediction")

    def learn(self, checks, repeat):
        self.fill((a,) for a in self.symbols)
        while True:
            machine = self.build()
            self.fill(checks)
            failure = _failure(machine, self.answers)
            if failure is None and repeat:
                self.fill((a, a, *s) for a in self.symbols for s in ((), *self.tests))
                failure = _failure(machine, self.answers)
            if failure is None:
                return machine
            if len(self.reps) >= self.limit:
                raise _LimitError
            self.split(machine, failure)


def _failure(machine, answers):
    for word, expected in answers.items():
        cursor = machine.start(word[0])
        for a in word[1:]:
            cursor = machine.step(cursor, a)
            if cursor is None:
                return word
        if cursor[0] != expected:
            return word
    return None


def learn_edits(query, alphabet, checks, *, limit=8, max_queries=None, repeat=False):
    """Infer an update rule from batch queries, returning an EditMachine or None.

    query receives a list of nonempty symbol tuples and returns one answer
    per tuple. Use either integers throughout or tuples of hashable items
    throughout. A missing answer (None) aborts learning. checks supplies
    example inputs to test after each refinement. Repeat probes also test
    doubled symbols followed by distinguishing suffixes.

    Try editing the end of a tuple, then the beginning if needed. max_queries
    bounds distinct questions per direction. Responses are shared across
    directions and every accepted machine agrees with all observations.
    Validate on independent examples before relying on the result.
    """
    symbols = tuple(alphabet)
    if not symbols or len(set(symbols)) != len(symbols):
        raise ValueError("expected distinct symbols in a nonempty alphabet")
    checks = tuple(map(tuple, checks))
    known = set(symbols)
    if any(not h or not known.issuperset(h) for h in checks):
        raise ValueError("checks must be nonempty words over the alphabet")
    if limit < 1 or (max_queries is not None and max_queries < 0):
        raise ValueError(
            "expected a positive state limit and a nonnegative query budget"
        )
    cache = {}
    kind = None

    def ask(pending):
        nonlocal kind
        fresh = [h for h in pending if h not in cache]
        if fresh:
            values = query(fresh)
            if not isinstance(values, Sequence) or len(values) != len(fresh):
                raise ValueError("expected one answer per query")
            for h, v in zip(fresh, values, strict=True):
                if v is None:
                    raise _MissingError
                if kind is None:
                    kind = type(v)
                if type(v) is not kind or kind not in (int, tuple):
                    raise ValueError("expected consistent integer or tuple answers")
                cache[h] = v
        return {h: cache[h] for h in pending}

    for reverse in (False, True):
        try:
            trial = _Trial(ask, symbols, reverse, limit, max_queries)
            machine = trial.learn(checks, repeat)
            if not reverse or _failure(machine, cache) is None:
                return machine
        except _LimitError:
            if kind is not tuple:
                return None
        except _MissingError:
            return None
    return None
