"""Learn binary programs that combine the integer answers for adjacent chunks."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from wandering_light.stack_machine import Int, Lst

from .probe import Probe
from .teach import Lesson, teach

if TYPE_CHECKING:
    from .words import Word


@dataclass(frozen=True)
class Merge:
    """Only a confirmed fit has a word. Actions describe the practice fit."""

    word: Word | None = None
    actions: tuple[str, ...] = ()
    attempts: int = 0
    reason: str = "ok"
    both: bool = False


def _pairs(probe, body, streams, minimum):
    pairs = {}
    complete = 0
    for stream in streams:
        n = len(stream)
        if n < 2:
            continue
        intervals = [
            (i, i + width) for width in range(1, n + 1) for i in range(n - width + 1)
        ]
        values = probe(body, [(Lst(stream[i:j]),) for i, j in intervals])
        if not all(isinstance(v, Int) for v in values):
            continue
        complete += 1
        table = dict(zip(intervals, values, strict=True))
        for i, j in intervals:
            for k in range(i + 1, j):
                args = table[i, k], table[k, j]
                if pairs.setdefault(args, table[i, j]) != table[i, j]:
                    return {}, "contradiction"
    if complete < minimum:
        return {}, "coverage"
    return pairs, "ok"


def _both(pairs):
    # For each fixed argument, varying the other must sometimes change the label.
    for slot in (0, 1):
        seen = {}
        for args, value in pairs.items():
            if seen.setdefault(args[slot], value) != value:
                break
        else:
            return False
    return True


def learn_merges(
    words,
    programs,
    practice,
    *,
    check=(),
    min_streams=1,
    limits=(2000, 7000, 25000),
    count=True,
):
    """Learn merge(left, right) in program order from list-to-integer bodies.

    Practice and each panel in check supply streams of plain ints. Only streams
    with at least two items and integer answers on every nonempty interval
    count toward min_streams in each panel.
    The first occurrence of each pair determines lesson order. Checking every
    split covers every parenthesization starting from the true singleton answers.
    The both flag records evidence from practice alone. Checks never affect search.
    """
    if min_streams < 1:
        raise ValueError("min_streams must be positive")
    probe = Probe()
    streams = [tuple(map(Int, row)) for row in practice]
    results = {}
    lessons = []
    for name, body in programs.items():
        pairs, reason = _pairs(probe, body, streams, min_streams)
        results[name] = Merge(reason=reason, both=_both(pairs))
        if pairs:
            lessons.append(Lesson(name, "ii", tuple(pairs.items())))

    fits = teach(words, lessons, limits=limits, count=count, reuse=False)
    for lesson, fit in zip(lessons, fits, strict=True):
        name = lesson.name
        results[name] = replace(
            results[name],
            word=fit.word,
            actions=fit.actions,
            attempts=fit.attempts,
            reason=fit.reason,
        )
    for panel in check:
        streams = [tuple(map(Int, row)) for row in panel]
        for name, result in results.items():
            if result.word is None:
                continue
            pairs, reason = _pairs(probe, programs[name], streams, min_streams)
            if pairs and probe(result.word.body, list(pairs)) != list(pairs.values()):
                reason = "differs"
            if reason != "ok":
                results[name] = replace(result, word=None, reason=f"check-{reason}")
    return results
