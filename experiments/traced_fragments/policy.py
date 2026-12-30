"""Estimate the cost of each stack word from search traces.

Each occurrence is a classification target. Copy instructions have a
separate fixed price. The conditional model adds regularized log-odds to
the marginal model. Only the fitted matrix travels with the solver.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from functools import cache
from pathlib import Path

import numpy as np

from experiments.learned_words.run import provenance, sha256, tuning
from experiments.price_fit import fit_weights
from experiments.relational_features import relations
from experiments.search_prices import prices
from wandering_light.stack_machine import Int, Lst, MachineError, parse_stack
from wandering_light.stack_pbe import BASIS, load

from . import stopping, work
from .library import compress_paths, counts, learned_words
from .words import vocabulary


def numbers(x):
    if isinstance(x, Int):
        return (x.value,)
    if isinstance(x, Lst):
        return tuple(n for item in x.items for n in numbers(item))
    return ()


def describe(x):
    v = numbers(x)
    n = len(v)
    return [
        isinstance(x, Int),
        not n,
        n == 1,
        n == 2,
        n == 3,
        math.log1p(n),
        len(set(v)) / max(n, 1),
        v == tuple(sorted(v)),
        v == tuple(sorted(v, reverse=True)),
        min(v, default=0) < 0,
        all(i > 0 for i in v),
        all(i % 2 == 0 for i in v),
        all(i % 2 != 0 for i in v),
        all(i in (0, 1) for i in v),
        math.log1p(max(map(abs, v), default=0)) / 2,
        any(isinstance(t, Lst) for t in getattr(x, "items", ())),
    ]


def compare(x, y):
    a, b = numbers(x), numbers(y)
    i, j = len(a), len(b)
    s, t = set(a), set(b)
    return [
        isinstance(x, Int),
        x == y,
        s == t,
        t <= s,
        s <= t,
        len(s & t) / max(1, len(t)),
        i == j,
        i > j,
        abs(i - j) == 1,
        i == 2 * j,
        j == 2 * i,
        j == a[0] if a else False,
        b == (i,),
        b == (len(s),),
        bool(a and b) and a[0] == b[0],
        bool(a and b) and a[-1] == b[-1],
        b == a[:j],
        b == a[i - j :],
        tuple(sorted(a)) == tuple(sorted(b)),
        b == (sum(a),),
        b == (min(a, default=None),),
        b == (max(a, default=None),),
        min(b, default=0) >= min(a, default=0),
        max(b, default=0) <= max(a, default=0),
        max(map(abs, b), default=0) > 2 * max(map(abs, a), default=0),
    ]


def features(inputs, outputs):
    """Permutation-invariant summaries over the shown pairs and arguments."""
    rows = []
    seen = set()
    for given, wanted in zip(inputs, outputs, strict=True):
        xs = parse_stack(given, basis=BASIS)
        ys = parse_stack(wanted, basis=BASIS)
        if not xs or len(ys) != 1:
            return None  # Let the solver classify unsupported stack shapes.
        (y,) = ys
        seen.add(y)
        args = np.array([describe(x) + compare(x, y) for x in xs], dtype=np.float64)
        rows.append([len(xs), *describe(y), *args.mean(0), *args.max(0)])
    a = np.array(rows)
    return np.concatenate(([len(seen) / len(rows)], a.mean(0), a.std(0)))


def _leaves(x):
    if isinstance(x, Int):
        return (x.value,), 0
    if not isinstance(x, Lst):
        return (), 0
    children = [_leaves(t) for t in x.items]
    return (
        tuple(v for seq, _ in children for v in seq),
        1 + max((h for _, h in children), default=0),
    )


def relation_features(inputs, outputs):
    """Encode sizes and equality patterns without using numeric comparisons."""
    pairs = []
    for given, wanted in zip(inputs, outputs, strict=True):
        xs = parse_stack(given, basis=BASIS)
        ys = parse_stack(wanted, basis=BASIS)
        if not xs or len(ys) != 1:
            return None
        pairs.append(([_leaves(x) for x in xs], _leaves(ys[0])))
    return relations(pairs)


def subgoals(task, actions, words):
    """Use proper fragments of a verified solution as extra training goals.

    The program stack below stores one postfix fragment per temporary.
    Only original shown inputs enter replay, and nothing here is called
    during solving.
    """
    from dataclasses import replace

    from wandering_light.stack_machine import Config, format_stack
    from wandering_light.stack_pbe import run_program

    from .words import expand_path

    stacks = [parse_stack(x, basis=BASIS) for x in task.inputs]
    ids = {word.name: i for i, word in enumerate(words)}
    fragments = []
    seen = set()
    for a in actions[:-1]:
        if a.startswith("copy-"):
            fragments.append([a])
            continue
        start = len(fragments) - len(words[ids[a]].args)
        fragment = (*[token for part in fragments[start:] for token in part], a)
        fragments[start:] = [fragment]
        if len(fragment) == 1 or fragment in seen:
            continue
        seen.add(fragment)
        indices = [
            ids[t] if t in ids else len(words) + int(t.removeprefix("copy-"))
            for t in fragment
        ]
        program, _ = expand_path(indices, words, len(stacks[0]))
        outputs = []
        for stack in stacks:
            result = run_program(program, stack)
            if isinstance(result, str):
                break
            outputs.append(format_stack(Config(result[0])))
        if len(outputs) == len(stacks) and len(set(outputs)) > 1:
            yield replace(task, outputs=tuple(outputs)), Counter(fragment)


def training_paths(tasks, paths, *, words=None, submitted=False):
    """First eligible path per mining task. Submitted mode ignores all grades."""
    by_name = {
        t.behaviour: t for t in tasks if not tuning(t.behaviour) and t.split == "train"
    }
    used = set()
    for path in paths:
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                name = row["behaviour"]
                if name not in by_name or name in used:
                    continue
                if submitted:
                    if row.get("program") is None:
                        continue
                elif row.get("solved") is not True:
                    continue
                actions = row["actions"]
                if words is not None and any(
                    a not in words and not a.startswith("copy-") for a in actions
                ):
                    continue
                used.add(name)
                yield by_name[name], actions


def verified_paths(tasks, paths, *, words=None):
    """Keep the verified-only interface used by existing experiment scripts."""
    return training_paths(tasks, paths, words=words)


def training_rows(tasks, paths, *, hindsight=False, submitted=False):
    words = vocabulary(lift=True)
    for task, actions in training_paths(tasks, paths, submitted=submitted):
        yield task, Counter(actions)
        if hindsight:
            yield from subgoals(task, actions, words)


def extend_rows(rows, tasks, paths, words, *, submitted=False):
    """Keep the original dictionary and supervised word mass."""
    names = {w.name for w in words}
    original = {task.behaviour for task, _ in rows}
    extra = [
        (task, Counter(a for a in actions if a in names))
        for task, actions in training_paths(
            tasks, paths, words=names, submitted=submitted
        )
        if task.behaviour not in original
    ]
    mass = sum(count for _, counts in rows for a, count in counts.items() if a in names)
    total = mass + sum(counts.total() for _, counts in extra)
    if not mass:
        return rows + extra, len(extra), 1.0
    weighted = [
        (task, Counter({a: count * mass / total for a, count in counts.items()}))
        for task, counts in rows + extra
    ]
    return weighted, len(extra), mass / total


def _matrices(rows, words, encode=None):
    encode = encode or features
    x = np.stack([encode(t.inputs, t.outputs) for t, _ in rows])
    y = np.array([[c[w.name] for w in words] for _, c in rows], dtype=np.float64)
    center, scale = x.mean(0), np.maximum(x.std(0), 0.25)
    return (x - center) / scale, y, center, scale


def fit_pcg(rows, words, regularization, *, encode=None):
    x, y, center, scale = _matrices(rows, words, encode)
    prior = np.log((y.sum(0) + 1) / (y.sum() + len(words)))
    return {
        "prior": prior,
        "weight": fit_weights(x, y, prior, regularization),
        "center": center,
        "scale": scale,
    }


def fit(rows, words, regularization, *, encode=None):
    import torch

    torch.set_num_threads(1)
    torch.manual_seed(0)
    x, y, center, scale = _matrices(rows, words, encode)
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    prior = torch.log((y.sum(0) + 1) / (y.sum() + len(words)))
    weight = torch.zeros(
        (x.shape[1], len(words)), dtype=torch.float64, requires_grad=True
    )
    opt = torch.optim.LBFGS([weight], max_iter=80, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        logits = prior + x @ weight
        obj = (
            -(y * logits.log_softmax(1)).sum()
            + 0.5 * regularization * weight.square().sum()
        )
        obj.backward()
        return obj

    opt.step(loss)
    return {
        "prior": prior.numpy(),
        "weight": weight.detach().numpy(),
        "center": center,
        "scale": scale,
    }


def failure_odds(tasks, paths, words):
    """Smoothed log odds of a wrong fit, relative to all shown fits on mine."""
    mine = {
        t.behaviour for t in tasks if t.split == "train" and not tuning(t.behaviour)
    }
    candidates = {}
    for p in paths:
        with p.open() as f:
            for r in map(json.loads, f):
                if (
                    r["behaviour"] in mine
                    and r.get("shown")
                    and r["solved"] is not None
                ):
                    key = (r["behaviour"], tuple(r["actions"]))
                    candidates[key] = r["solved"]
    right = Counter()
    wrong = Counter()
    for (_, actions), solved in candidates.items():
        (right if solved else wrong).update(set(actions))
    base = (len(candidates) - sum(candidates.values()) + 1) / (len(candidates) + 2)

    def odds(name):
        return math.log(
            (wrong[name] + 10 * base) / (right[name] + 10 * (1 - base))
        ) - math.log(base / (1 - base))

    return np.array([odds(w.name) for w in words])


class Policy:
    def __init__(self, words, model, *, strength, condition, length=0, risk=0):
        self.base = np.array([w.cost for w in words])
        self.strength = strength
        self.condition = condition
        self.model = model
        self.encode = (
            relation_features
            if model is not None and model.get("relational", False)
            else features
        )
        names = [w.name for w in words]
        known = (
            json.loads(str(model["metadata"]))["word_names"]
            if model is not None and "metadata" in model
            else names
        )
        index = {name: i for i, name in enumerate(known)}
        self.active = [i for i, name in enumerate(names) if name in index]
        self.ids = [index[names[i]] for i in self.active]
        self.extra = length * np.log([len(w.body) for w in words])
        if risk:
            if model is None or "failure" not in model:
                raise ValueError("risk pricing requires a model fitted with grades")
            self.extra[self.active] += risk * model["failure"][self.ids]

    def __call__(self, inputs, outputs):
        m = self.model
        if m is None:
            return self.rounded(self.base)
        row = None
        if self.condition and "weight" in m:
            try:
                row = self.encode(inputs, outputs)
            except (MachineError, OverflowError, RecursionError):
                row = None
            if row is None:
                return self.rounded(self.base)
        price = prices(m, row, condition=self.condition)
        # Transfer between libraries by word name. A new word starts at
        # its fixed price until the next training harvest teaches it.
        estimate = self.base.astype(float)
        estimate[self.active] = price[self.ids]
        blended = self.base + self.strength * (estimate - self.base)
        return self.rounded(blended)

    def rounded(self, costs):
        return np.clip(np.rint(costs + self.extra), 3, 24).astype(int).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("rows", type=Path, nargs="+")
    parser.add_argument("--reg", type=float, default=16)
    parser.add_argument(
        "--optimizer",
        choices=("lbfgs", "pcg"),
        default="lbfgs",
        help="fit with PyTorch L-BFGS or 40 preconditioned conjugate gradient steps in NumPy",
    )
    parser.add_argument(
        "--family", help="restrict the training harvest to one traced source family"
    )
    parser.add_argument(
        "--feedback",
        choices=("verified", "submitted"),
        default="verified",
        help="learn from verified solutions or all submitted paths without grades",
    )
    parser.add_argument(
        "--fit-stopping",
        action="store_true",
        default=argparse.SUPPRESS,
        help="also predict errors from --verify-early practice proposals",
    )
    parser.add_argument("--hindsight", action="store_true")
    parser.add_argument("--lift", action="store_true")
    parser.add_argument(
        "--extend",
        type=Path,
        nargs="+",
        help="add paths in the fitted vocabulary at matched word mass",
    )
    parser.add_argument(
        "--library-size",
        type=int,
        default=0,
        help="mine and reprice typed functions from verified expression trees",
    )
    parser.add_argument(
        "--work-profile", type=Path, help="measurements from the training search"
    )
    parser.add_argument(
        "--skip-fraction",
        type=float,
        default=0.35,
        help="share of work on unused pairs to filter when a profile is supplied",
    )
    args = parser.parse_args()
    if args.optimizer == "pcg" and args.reg <= 0:
        parser.error("--optimizer pcg requires positive --reg")
    if not 0 <= args.skip_fraction <= 1:
        parser.error("--skip-fraction must be in [0,1]")
    submitted = args.feedback == "submitted"
    if args.library_size < 0 or (args.library_size and args.hindsight):
        parser.error(
            "--library-size must be nonnegative and cannot be combined with --hindsight"
        )
    meta = provenance(sys.argv)
    tasks = load(args.train)
    if args.family:
        tasks = [t for t in tasks if t.tags[2] == args.family]
    words = vocabulary(lift=args.lift)
    if args.library_size:
        paths, extra, compression = compress_paths(
            training_paths(tasks, args.rows, submitted=submitted), args.library_size
        )
        rows = counts(paths)
        words.extend(learned_words(extra))
        meta.update(extra=extra, compression=compression)
    else:
        rows = list(
            training_rows(
                tasks, args.rows, hindsight=args.hindsight, submitted=submitted
            )
        )
    if args.work_profile:
        names = {w.name for w in words}
        if not args.library_size:
            paths = list(
                training_paths(tasks, args.rows, words=names, submitted=submitted)
            )
        if args.extend:
            seen = {task.behaviour for task, _ in paths}
            paths.extend(
                (task, path)
                for task, path in training_paths(
                    tasks, args.extend, words=names, submitted=submitted
                )
                if task.behaviour not in seen
            )
    if args.extend:
        rows, added, reweight = extend_rows(
            rows, tasks, args.extend, words, submitted=submitted
        )
        meta.update(
            extend_sha256=[sha256(p) for p in args.extend],
            extended_tasks=added,
            reweight=reweight,
        )
    fit_model = fit_pcg if args.optimizer == "pcg" else fit
    if getattr(args, "fit_stopping", False):
        if submitted:
            parser.error("--fit-stopping requires verified practice labels")
        # Share the shown-pair representation, including across both fits.
        encode = cache(features)
        model = fit_model(rows, words, args.reg, encode=encode)
        try:
            model.update(stopping.fit(tasks, args.rows, encode))
        except ValueError as exc:
            parser.error(str(exc))
    else:
        model = fit_model(rows, words, args.reg)
    if args.work_profile:
        measured = work.read(
            args.work_profile,
            words,
            train_sha256=sha256(args.train),
            family=args.family,
        )
        model["blocked"] = work.filter_pairs(
            words, measured, (a for _, a in paths), args.skip_fraction
        )
        meta["work_sha256"] = sha256(args.work_profile)
    if not submitted:
        model["failure"] = failure_odds(tasks, args.rows, words)
    meta.update(
        seed=0,
        config=vars(args),
        word_names=[w.name for w in words],
        train_sha256=sha256(args.train),
        rows_sha256=[sha256(p) for p in args.rows],
        fit_tasks=len({t.behaviour for t, _ in rows}),
        fit_goals=len(rows),
    )
    with args.out.open("xb") as f:
        np.savez(f, **model, metadata=json.dumps(meta, default=str))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
