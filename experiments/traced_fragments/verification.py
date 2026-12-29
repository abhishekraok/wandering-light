"""Label practice answers with a bounded probe, asking Python about unknowns."""

from __future__ import annotations

from functools import cache
from typing import NamedTuple

from experiments.learned_words.run import tuning
from wandering_light.stack_machine import parse_stack, value_key
from wandering_light.stack_pbe import BASIS
from wandering_light.stack_pbe_eval import _matches

from .probe import Probe


class PracticeLabel(NamedTuple):
    shown: bool
    solved: bool


@cache
def checker():
    return Probe()


def label(program, task):
    """Generate training targets. Use ordinary independent grading for evaluation."""
    if task.split != "train" or tuning(task.behaviour):
        raise ValueError("selective verification needs a training task outside tune")

    body = tuple(program)
    pairs = list(zip(task.inputs, task.outputs, strict=True))
    n = len(pairs)
    pairs.extend(zip(task.held_out_inputs, task.held_out_outputs, strict=True))
    results = checker()(body, [parse_stack(x, basis=BASIS) for x, _ in pairs])

    def matches(start, stop):
        unknown = []
        for i in range(start, stop):
            got = results[i]
            if got is None:
                unknown.append(pairs[i])
                continue
            wanted = parse_stack(pairs[i][1], basis=BASIS)
            if len(wanted) != 1 or value_key(got) != value_key(wanted[0]):
                return False
        # Some correct programs exceed the probe's fuel or need a wider VM.
        return all(_matches(body, x, y) is True for x, y in unknown)

    shown = matches(0, n)
    return PracticeLabel(shown, shown and matches(n, len(pairs)))
