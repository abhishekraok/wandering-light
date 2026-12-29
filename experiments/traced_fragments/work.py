"""Use work observed in earlier searches to budget future ones."""

from __future__ import annotations

import json
import warnings

import numpy as np

from .compare import fragment_tree


def extension_cutoff(path, forward_limit):
    """Lower quartile of final work on searches that used the forward budget.

    Practice counts include the backward pass. At deployment the decision
    sees executions only up to the point where that pass would begin.
    """
    with path.open() as f:
        counts = sorted(
            r["executions"]
            for r in map(json.loads, f)
            if "executions" in r
            and r["attempts"] - r.get("join_attempts", 0) == forward_limit
        )
    if not counts:
        raise ValueError("no practice rows used the specified forward allowance")
    return counts[(len(counts) - 1) // 4]


def align(values, names, words):
    """Transfer by name. Newly added operations have no measured work."""
    by_name = {name: i for i, name in enumerate(names)}
    source = [by_name[w.name] for w in words if w.name in by_name]
    target = [i for i, w in enumerate(words) if w.name in by_name]
    result = np.zeros((len(words), 2, len(words)), dtype=values.dtype)
    if source:
        result[np.ix_(target, [0, 1], target)] = values[np.ix_(source, [0, 1], source)]
    return result


def filter_pairs(words, work, paths, fraction):
    """Protect observed solutions and reads. Pool the two slots of a commutative word."""
    ids = {w.name: i for i, w in enumerate(words)}
    lookup = {w.name: w for w in words}
    mass = work.astype(float)

    def protect(tree):
        if tree[0] == "copy":
            return
        w = ids[tree[0]]
        for j, child in enumerate(tree[1:]):
            if child[0] != "copy":
                k = ids[child[0]]
                mass[w, j, k] = 0
                if words[w].commutes:
                    mass[w, 1 - j, k] = 0
                protect(child)

    for path in paths:
        tree = fragment_tree(path, lookup)
        if tree is None:
            raise ValueError("invalid training path for work profile")
        protect(tree)
    for i, word in enumerate(words):
        if word.commutes:
            mass[i, :] = mass[i].mean(axis=0)
    ordered = np.sort(mass[mass > 0])[::-1]
    if not ordered.size or not fraction:
        return np.zeros_like(mass, dtype=bool)
    cumulative = ordered.cumsum()
    threshold = ordered[cumulative.searchsorted(fraction * cumulative[-1])]
    return mass >= threshold


def read(path, words, *, train_sha256=None, family=None):
    with np.load(path) as z:
        meta = json.loads(str(z["metadata"]))
        if family or (
            train_sha256 and meta.get("payload_sha256", train_sha256) != train_sha256
        ):
            warnings.warn(
                "A work profile aggregates its entire mining slice. Check that its source "
                "groups match this fit, including any family restriction.",
                stacklevel=2,
            )
        # Separate inductions can reuse the name learn-0 for unrelated bodies.
        # Changing a price alone does not change what an operation computes.
        names = meta["word_names"]
        if "library" in meta:
            known = {w.name: (w.args, list(w.body), w.commutes) for w in words}
            compatible = {
                name
                for name, args, _, body, commutes in meta["library"]
                if known.get(name) == (args, body, commutes)
            }
            names = [name if name in compatible else None for name in names]
        return align(z["work"], names, words)
