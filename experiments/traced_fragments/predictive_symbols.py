"""Use search to extrapolate the response columns of predictive state machines."""

from dataclasses import dataclass

from wandering_light.stack_machine import Int

from .probe import Probe
from .teach import Lesson, Outcome, teach


@dataclass(frozen=True)
class SymbolPrograms:
    fits: tuple[Outcome, ...]
    layout: dict[str, tuple[tuple[int, int], ...]]

    def predict(self, alphabet):
        """Predict tables for Basis.compile. Missing or failed fits give None."""
        alphabet = _symbols(alphabet)
        inputs = [(Int(x),) for x in alphabet]
        values = []
        probe = Probe()
        for result in self.fits:
            row = probe(result.word.body, inputs) if result.word else ()
            if result.word and all(isinstance(x, Int) for x in row):
                values.append(tuple(x.value for x in row))
            else:
                values.append(None)

        def restore(columns):
            if any(values[j] is None for j, _ in columns):
                return None
            return tuple(tuple(v + base for v in values[j]) for j, base in columns)

        return {name: restore(columns) for name, columns in self.layout.items()}


def _symbols(alphabet):
    alphabet = tuple(alphabet)
    if not alphabet or not all(type(x) is int for x in alphabet):
        raise ValueError("expected integer symbols")
    if len(set(alphabet)) != len(alphabet):
        raise ValueError("expected distinct symbols")
    return alphabet


def learn_symbols(words, alphabet, tables, *, center=True, limits=(2000, 7000, 25000)):
    """Learn an integer program per distinct response column, in first-seen order.

    tables maps names to complete Basis.responses results on this alphabet.
    With centering, equal differences from the first response share a program.
    New symbol predictions may disagree with the original. Validate on fresh
    sequences before relying on them.
    """
    alphabet = _symbols(alphabet)
    layout = {}
    unique = {}
    lessons = []
    for name, columns in tables.items():
        if not columns:
            raise ValueError("expected a nonempty response table")
        entries = []
        for column in columns:
            if len(column) != len(alphabet) or any(type(y) is not int for y in column):
                raise ValueError("expected one integer per symbol")
            base = column[0] if center else 0
            key = tuple(y - base for y in column)
            if key not in unique:
                j = unique[key] = len(lessons)
                examples = tuple(
                    ((Int(x),), Int(y)) for x, y in zip(alphabet, key, strict=True)
                )
                lessons.append(Lesson(f"response-{j}", "i", examples))
            entries.append((unique[key], base))
        layout[name] = tuple(entries)
    fits = teach(words, lessons, count=True, reuse=False, limits=limits)
    return SymbolPrograms(tuple(fits), layout)
