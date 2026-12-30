"""Abstract reusable typed stack words from verified search trajectories."""

from __future__ import annotations

from collections import Counter
from itertools import count

from experiments.search_prices import Candidates

from .compare import fragment_tree
from .words import Word, copy_at, vocabulary


def _instantiations(tree, words):
    """Yield patterns with up to two typed holes and their bound subtrees."""

    def options(node, bindings, kind):
        name = node[0]
        if kind:
            key = (node, kind)
            if key in bindings:
                yield (bindings.index(key),), bindings
            elif len(bindings) < 2:
                yield (len(bindings),), (*bindings, key)
        if name == "copy":
            return
        work = [((name,), bindings)]
        for arg_type, child in zip(words[name].args, node[1:], strict=True):
            work = [
                ((*prefix, part), updated)
                for prefix, previous in work
                for part, updated in options(child, previous, arg_type)
            ]
        yield from work

    for pattern, bindings in options(tree, (), None):
        if bindings:
            yield (
                (pattern, "".join(kind for _, kind in bindings)),
                tuple(node for node, _ in bindings),
            )


def _parts(tree):
    if tree[0] == "copy" or isinstance(tree[0], int):
        return [tree[0]]
    return [token for child in tree[1:] for token in _parts(child)] + [tree[0]]


def _invent(pattern, index, words):
    tree, args = pattern
    body = []
    depth = 0
    for token in _parts(tree):
        if isinstance(token, int):
            body.extend(copy_at(len(args) - token - 1 + depth))
        else:
            word = words[token]
            depth -= len(word.args)
            body.extend(word.body)
        depth += 1
    assert depth == 1
    body.extend(["swap", "drop"] * len(args))
    return Word(f"learn-{index}", args, 13, tuple(body), False)


def _choose(support, limit, words):
    def savings(pattern):
        size = len(_parts(pattern[0]))
        return (size - 1 - len(pattern[1])) * support[pattern] - size

    ordered = sorted(
        (pattern for pattern in support if savings(pattern) > 0),
        key=lambda pattern: (-savings(pattern), -support[pattern], str(pattern)),
    )
    # A replacement menu can still contain earlier learned functions.
    indices = (i for i in count() if f"learn-{i}" not in words)
    return {
        p: {
            "word": _invent(p, next(indices), words),
            "pattern": p[0],
            "saved": savings(p),
            "uses": support[p],
            "parts": [a for a in _parts(p[0]) if isinstance(a, str)],
        }
        for p in ordered[:limit]
    }


def _inline(actions, words, definitions):
    """Retire local action IDs, substituting each argument at all its uses."""
    if not any(a in definitions for a in actions):
        return actions

    def bind(pattern, args):
        if isinstance(pattern[0], int):
            yield from emit(args[pattern[0]])
        else:
            for child in pattern[1:]:
                yield from bind(child, args)
            yield pattern[0]

    def emit(node):
        name = node[0]
        if name == "copy":
            yield f"copy-{node[1]}"
        elif name in definitions:
            yield from bind(definitions[name], node[1:])
        else:
            for child in node[1:]:
                yield from emit(child)
            yield name

    return list(emit(fragment_tree(actions, words)))


class OnlineLibrary:
    """Keep only bounded templates and the current batch's definitions."""

    def __init__(self, words, limit, capacity):
        self.base = {w.name: w for w in words}
        self.current = self.base
        self.definitions = {}
        self.table = Candidates(capacity)
        self.limit = limit

    def observe(self, row, actions):
        path = _inline(actions, self.current, self.definitions)
        seen = set()

        def visit(tree):
            if tree[0] == "copy":
                return
            for key, _ in _instantiations(tree, self.base):
                if 1 + len(key[1]) < len(_parts(key[0])) <= 8:
                    seen.add(key)
            for child in tree[1:]:
                visit(child)

        visit(fragment_tree(path, self.base))
        self.table.observe(row, sorted(seen, key=str))
        return path

    def select(self):
        entries = self.table.entries
        chosen = _choose(
            {k: v.count for k, v in entries.items()}, self.limit, self.base
        )
        extra = list(chosen.values())
        self.current = self.base | {e["word"].name: e["word"] for e in extra}
        self.definitions = {e["word"].name: e["pattern"] for e in extra}
        return extra, [entries[k] for k in chosen]


def induce(examples, limit):
    """Return compressed fit rows, named word metadata and the compression fraction."""
    paths, extra, fraction = compress_paths(examples, limit)
    return counts(paths), extra, fraction


def counts(paths):
    return [
        (t, Counter(a for a in actions if not a.startswith("copy-")))
        for t, actions in paths
    ]


def compress_paths(examples, limit, *, base_words=None):
    """Compress paths using an optional replacement for the lifted vocabulary."""
    if base_words is None:
        base_words = vocabulary(lift=True)
    words = {word.name: word for word in base_words}
    trees, patterns = {}, {}
    support = Counter()

    def visit(tree, seen):
        if tree[0] == "copy":
            return
        if tree not in patterns:
            patterns[tree] = list(_instantiations(tree, words))
        seen.update(pattern for pattern, _ in patterns[tree])
        for child in tree[1:]:
            visit(child, seen)

    for task, actions in examples:
        if task.behaviour in trees:
            continue
        tree = fragment_tree(actions, words)
        if tree is None:
            raise ValueError(f"Invalid fragment trajectory for {task.behaviour}")
        trees[task.behaviour] = (task, tree)
        seen = set()
        visit(tree, seen)
        support.update(sorted(seen, key=str))

    chosen = _choose(support, limit, words)
    lexicon = {pattern: info["word"] for pattern, info in chosen.items()}
    cache = {}

    def compress(tree):
        if tree in cache:
            return cache[tree]
        if tree[0] == "copy":
            return [f"copy-{tree[1]}"]
        best = [token for child in tree[1:] for token in compress(child)] + [tree[0]]
        for pattern, bindings in patterns[tree]:
            if pattern not in lexicon:
                continue
            candidate = [token for child in bindings for token in compress(child)]
            candidate.append(lexicon[pattern].name)
            if len(candidate) < len(best):
                best = candidate
        cache[tree] = best
        return best

    rows = []
    original, compressed = 0, 0
    for task, tree in trees.values():
        actions = compress(tree)
        rows.append((task, actions))
        original += len(_parts(tree))
        compressed += len(actions)
    extra = list(chosen.values())
    return rows, extra, 1 - compressed / original if original else 0.0


def learned_words(extra):
    """Restore words after JSON round-tripping the extra vocabulary metadata."""
    words = []
    for entry in extra:
        name, args, cost, body, commutes = entry["word"]
        words.append(Word(name, args, cost, tuple(body), commutes))
    return words
