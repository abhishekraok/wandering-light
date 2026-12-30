"""Recognize the operations of a changed stack machine before restoring a policy."""

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

from experiments.diagnostic_queries import Match, Plan, build_plans
from wandering_light.stack_machine import Int, Lst

from . import migrate
from .probe import Probe
from .words import Word


def _kind(value):
    if isinstance(value, Int):
        return "i"
    if isinstance(value, Lst):
        return "l"
    return type(value)


@cache
def _panel(args):
    inputs = migrate._panel(args)[0]
    if len(args) == 2:
        opposite = migrate._panel(args[::-1])[0]
        inputs = tuple(dict.fromkeys((*inputs, *(xs[::-1] for xs in opposite))))
    return inputs


class Bound(NamedTuple):
    words: list[Word]
    matches: dict[object, Match]
    bindings: dict[str, tuple[object, bool]]


@dataclass
class Catalog:
    """Descriptors and query plans. No executable bodies from the old machine."""

    descriptors: dict[str, tuple[str, int, bool]]
    plans: dict[str, Plan]

    def bind(self, handles, call, compile_call, *, checks=2, aliases=False):
        """Bind old names to a mapping of new handles to argument signatures.

        call(handle, operands) returns a stack value or None on failure.
        compile_call(handle) supplies the VM instructions after matching.
        Pass the returned words to portable.restore as available operations.

        By default take the first matching name per handle. With aliases,
        bind all consistent names. Keep the first handle for each name.
        The extra checks may catch unfamiliar behavior but cannot certify
        equivalence. Use checks=0 for a known subset of the old machine.
        """
        matches, bindings = {}, {}
        for handle, sig in handles.items():
            if sig not in self.plans:
                matches[handle] = Match((), ())
                continue
            match = self.plans[sig].identify(
                lambda xs, h=handle: call(h, xs), checks=checks
            )
            matches[handle] = match
            for name, reverse in match.candidates:
                bindings.setdefault(name, (handle, reverse))
                if not aliases:
                    break

        words = []
        for name, (sig, cost, commutes) in self.descriptors.items():
            if name in bindings:
                handle, reverse = bindings[name]
                prefix = ("swap",) if reverse else ()
                body = prefix + tuple(compile_call(handle))
                words.append(Word(name, sig, cost, body, commutes))
        return Bound(words, matches, bindings)


def observe(words):
    """Learn to identify typed operations even when two arguments are reversed."""
    probe = Probe()
    descriptors = {}
    rows = defaultdict(dict)
    for word in words:
        name, sig = word.name, word.args
        if name in descriptors:
            raise ValueError("expected distinct operation names")
        descriptors[name] = (sig, word.cost, word.commutes)
        inputs = _panel(sig)
        outputs = tuple(probe(word.body, list(inputs)))
        rows[sig][name, False] = outputs
        if len(sig) == 2:
            lookup = dict(zip(inputs, outputs, strict=True))
            rows[sig[::-1]][name, True] = tuple(
                lookup[xs[::-1]] for xs in _panel(sig[::-1])
            )
    panels = {sig: _panel(sig) for sig in rows}
    return Catalog(descriptors, build_plans(panels, rows, kind=_kind))
