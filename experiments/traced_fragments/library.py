"""Abstract reusable typed stack words from verified search trajectories."""

from __future__ import annotations

from collections import Counter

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


def induce(examples, limit):
    """Return compressed fit rows, named word metadata and the compression fraction."""
    paths, extra, fraction = compress_paths(examples, limit)
    return counts(paths), extra, fraction


def counts(paths):
    return [
        (t, Counter(a for a in actions if not a.startswith("copy-")))
        for t, actions in paths
    ]


def compress_paths(examples, limit):
    """Preserve compressed paths so a learner can inspect the edges."""
    words = {word.name: word for word in vocabulary(lift=True)}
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

    def savings(pattern):
        size = len(_parts(pattern[0]))
        return (size - 1 - len(pattern[1])) * support[pattern] - size

    ordered = sorted(
        (pattern for pattern in support if savings(pattern) > 0),
        key=lambda pattern: (-savings(pattern), -support[pattern], str(pattern)),
    )
    lexicon = {
        pattern: _invent(pattern, index, words)
        for index, pattern in enumerate(ordered[:limit])
    }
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
    extra = [
        {
            "word": word,
            "pattern": pattern[0],
            "saved": savings(pattern),
            "uses": support[pattern],
            "parts": [token for token in _parts(pattern[0]) if isinstance(token, str)],
        }
        for pattern, word in lexicon.items()
    ]
    return rows, extra, 1 - compressed / original if original else 0.0


def learned_words(extra):
    """Restore words after JSON round-tripping the extra vocabulary metadata."""
    words = []
    for entry in extra:
        name, args, cost, body, commutes = entry["word"]
        words.append(Word(name, args, cost, tuple(body), commutes))
    return words
