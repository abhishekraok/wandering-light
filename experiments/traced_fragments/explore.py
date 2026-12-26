"""Learn single-call inverse proposals by exploring the machine before solving tasks.

python -m experiments.traced_fragments.explore --output inverses.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from experiments.learned_words.run import provenance, sha256
from wandering_light.stack_machine import Int, Lst, format_value

from . import inverses
from .probe import Probe
from .words import vocabulary

DRAWS = 8
ROUNDS = 4
MAX_SIZE = 16


def size(value):
    """Count list nodes and integers. Reject unsupported leaves, even inside lists."""
    if isinstance(value, Int):
        return 1
    if isinstance(value, Lst):
        return 1 + sum(size(x) for x in value.items)
    return MAX_SIZE + 1


def explore(words, probe, seed):
    """Sample uniformly from the distinct values available at each round's start."""
    rng = random.Random(seed)
    seen = defaultdict(dict)  # Insertion order determines the seeded sampling order.

    def remember(value):
        if size(value) <= MAX_SIZE:
            seen[inverses._kind(value)][value] = None

    for word in words:
        if not word.args:
            remember(probe(word.body, [()])[0])
    for _ in range(ROUNDS):
        pool = {kind: list(values) for kind, values in seen.items()}
        for word in words:
            if not word.args or any(t not in pool for t in word.args):
                continue
            columns = [rng.choices(pool[t], k=DRAWS) for t in word.args]
            for y in probe(word.body, list(zip(*columns, strict=True))):
                remember(y)

    # Restart the random stream for the split. Reserve every third value for
    # future checks, as in the ordinary inverse learner.
    rng = random.Random(seed)
    pools = [{}, {}]
    for kind in sorted(seen):
        values = list(seen[kind])
        rng.shuffle(values)
        for i, part in enumerate(pools):
            part[kind] = values[i::3]
    return pools


def bindings(word, args):
    """The goal is deepest. A known operand, when present, is on top.

    Each inverse must read the goal. Try the original order, then the swapped
    order, then using the goal twice. A unary call can ignore a known operand.
    """
    if word.args == args:
        yield word.body, ["copy-0"] if len(args) == 1 else ["copy-1", "copy-0"]
    if len(word.args) == 2 and word.args[::-1] == args and not word.commutes:
        yield ("swap", *word.body), ["copy-0", "copy-1"]
    if word.args == args[0] * len(word.args) and (
        len(args) == 2 or len(word.args) == 2
    ):
        prefix = ("drop",) if len(args) == 2 else ()
        repeat = ("dup",) if len(word.args) == 2 else ()
        yield (*prefix, *repeat, *word.body), [f"copy-{len(args) - 1}"] * len(word.args)


def matching(body, pending, probe):
    """Batch compatible questions by program. Stop testing each on its first miss."""
    alive = list(pending)
    for step in range(inverses.DEMONSTRATIONS):
        tested = [i for i in alive if step < len(pending[i])]
        if not tested:
            break
        actual = probe(body, [pending[i][step][0] for i in tested])
        failed = {
            i for i, y in zip(tested, actual, strict=True) if y != pending[i][step][1]
        }
        alive = [i for i in alive if i not in failed]
    return alive


def discover(words, questions, probe, seed):
    pending = defaultdict(dict)
    for i, question in enumerate(questions):
        if examples := inverses.demonstrations(question, seed):
            pending[question[0][2]][i] = examples
    rules = {}
    attempts = 0
    # Uniform action prices leave only the number of reads to break price ties.
    for word in sorted(words, key=lambda w: len(w.args)):
        if not word.args:
            continue
        for args, cases in pending.items():
            if not cases:
                continue
            for body, reads in bindings(word, args):
                attempts += len(cases)
                for i in matching(body, cases, probe):
                    del cases[i]  # Validate only the first fit, even if it fails.
                    question = questions[i]
                    forward = words[question[0][0]]
                    candidate = inverses.validate_rule(
                        question, forward, probe, body, word.cost, [*reads, word.name]
                    )
                    if candidate is not None:
                        rules[i] = candidate
    return attempts, [rules[i] for i in sorted(rules)]


class Meter:
    def __init__(self):
        self.vm = Probe()
        self.calls = 0

    def __call__(self, body, stacks):
        self.calls += len(stacks)
        return self.vm(body, stacks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    meta = provenance(sys.argv)
    words = vocabulary(lift=True)
    price = round(2 * math.log(len(words)))
    words = [w._replace(cost=price) for w in words]
    probe = Meter()
    pools = explore(words, probe, args.seed)
    exploration_calls = probe.calls
    cases = list(inverses.questions(words, pools, probe, args.seed))
    attempts, rules = discover(words, cases, probe, args.seed)
    values = [{k: [format_value(x) for x in v] for k, v in p.items()} for p in pools]
    folder = Path(inverses.__file__).parent
    sources = [
        Path(__file__),
        *(
            folder / name
            for name in (
                "inverses.py",
                "words.py",
                "probe.py",
                "probe.cpp",
                "table.hpp",
            )
        ),
        folder.parent / "learned_words/vm.hpp",
    ]
    meta.update(
        seed=args.seed,
        config=vars(args)
        | {
            "lift": True,
            "cost": price,
            "rounds": ROUNDS,
            "draw": DRAWS,
            "max_size": MAX_SIZE,
            "threshold": inverses.THRESHOLD,
            "values": inverses.VALUES,
            "demonstrations": inverses.DEMONSTRATIONS,
        },
        data={p.name: sha256(p) for p in sources},
        pool_sha=hashlib.sha256(json.dumps(values).encode()).hexdigest(),
        roles=len(cases),
        attempts=attempts,
        tests=probe.calls,
        exploration_calls=exploration_calls,
        rules=rules,
    )
    with args.output.open("x") as stream:
        json.dump(meta, stream, indent=2, default=str)
    if cases:
        print(f"Validated inverses for {len(rules) / len(cases):.2%} of eligible roles")


if __name__ == "__main__":
    main()
