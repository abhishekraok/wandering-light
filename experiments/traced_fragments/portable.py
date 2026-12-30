"""Move a fitted price model and its learned calls without archiving programs."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np

from experiments.learned_words.run import provenance, sha256
from wandering_light.stack_machine import Config, format_stack, parse_stack
from wandering_light.stack_pbe import BASIS

from . import library, migrate
from .probe import Probe

_PARAMETERS = ("prior", "center", "scale", "weight")


def _encode(value):
    data = json.dumps(value, separators=(",", ":")).encode()
    return np.frombuffer(data, np.uint8)


def _dependencies(tree):
    return {k for k in library._parts(tree) if isinstance(k, str)}


def save(path, checkpoint, base, *, examples="above_minimum", seed=40477):
    """Export one layer of invented calls and the standard conditional prices.

    The default records tests for calls above the minimum prior and their
    dependencies. Use "all" if even the least frequent calls are important,
    or "none" to drop unavailable operations without trying to teach them.
    """
    if examples not in ("above_minimum", "all", "none"):
        raise ValueError("expected examples to be above_minimum, all or none")
    base = list(base)
    names = [w.name for w in base]
    with np.load(checkpoint) as f:
        meta = json.loads(str(f["metadata"]))
        params = {k: f[k] for k in _PARAMETERS}
    trees = [(t["word"][0], t["word"][1], t["pattern"]) for t in meta.get("extra", [])]
    keys = names + [t[0] for t in trees]
    if keys != meta["word_names"] or len(set(keys)) != len(keys):
        raise ValueError("supply the original base operations in fitted order")
    prior = params["prior"]
    if prior.shape != (len(keys),) or params["weight"].shape[1] != len(keys):
        raise ValueError("expected one model column per operation")
    wanted = set(names) if examples == "all" else set()
    if examples == "above_minimum":
        floor = prior.min()
        wanted.update(k for k, p in zip(keys, prior, strict=True) if p > floor)
    for name, _, tree in trees:
        parts = _dependencies(tree)
        if not parts.issubset(names):
            raise ValueError("expected invented calls over base operations only")
        if name in wanted:
            wanted.update(parts)
    tests = {}
    if wanted:
        probe = Probe()
        for w in base:
            if w.name in wanted:
                pairs = [
                    (i, format_stack(Config((y,))))
                    for i, y in migrate._answers(w, probe)
                ]
                tests[w.name] = (w.args, w.cost, pairs)

    info = provenance(sys.argv)
    info.update(
        seed=seed,
        config={"examples": examples, "schema": 1},
        data={
            "checkpoint": sha256(Path(checkpoint)),
            "operations": hashlib.sha256(_encode(base)).hexdigest(),
        },
    )
    with Path(path).open("xb") as out:
        np.savez_compressed(
            out,
            structure=_encode([names, trees]),
            tests=_encode(tests),
            metadata=json.dumps(info),
            **params,
        )


def restore(path, available, *, attempts=100_000, repair=True):
    """Return the new menu, aligned price arrays and per-call repair outcomes.

    Surviving operations must keep their names and meanings. Supply them in
    search order. Repairs may use only those operations. Missing dependencies
    exclude an invention from both the search menu and the price normalizer.
    """
    available = list(available)
    source = {w.name: w for w in available}
    with np.load(path) as f:
        names, trees = json.loads(f["structure"].tobytes())
        params = {k: f[k] for k in _PARAMETERS}
        tests = json.loads(f["tests"].tobytes()) if repair else {}
        rng = random.Random(json.loads(str(f["metadata"]))["seed"])
    if not source or len(source) != len(available) or not source.keys() <= set(names):
        raise ValueError("expected a nonempty subset of the original base operations")

    lessons = []
    for name in sorted(tests.keys() - source.keys()):
        args, cost, pairs = tests[name]
        answers = [(i, parse_stack(y, basis=BASIS)[0]) for i, y in pairs]
        lessons.append(migrate._lesson(name, args, cost, answers, rng))
    outcomes = migrate.recover(available, lessons, attempts=attempts)
    for name, result in outcomes.items():
        if result.word is not None:
            source[name] = result.word

    menu = list(source.values())
    for j, (name, args, tree) in enumerate(trees):
        if _dependencies(tree) <= source.keys():
            word = library._invent((tree, args), j, source)
            menu.append(word._replace(name=name))
    index = {k: j for j, k in enumerate(names + [t[0] for t in trees])}
    columns = [index[w.name] for w in menu]
    params["prior"] = params["prior"][columns]
    params["weight"] = params["weight"][:, columns]
    return menu, params, outcomes
