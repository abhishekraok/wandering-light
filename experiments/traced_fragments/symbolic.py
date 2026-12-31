"""Learn prices and reusable expressions before guessing what the calls mean."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from experiments import compact_prices
from wandering_light.stack_machine import MachineError

from . import library, policy
from .words import Word


def _symbol(i):
    return f"op{i}"


def fit(
    examples,
    signatures,
    slots,
    *,
    limit=96,
    regularization=16.0,
    bits=None,
    correct=False,
):
    """Learn from (task, postfix path) pairs. No operation bodies are needed.

    Call IDs are integers in range(slots). Negative IDs read the original
    inputs, starting at -1 for the top. Signatures map observed IDs to
    argument types. Reserve a slot for every possible primitive operation.
    Use unique task.behaviour keys as in library.compress_paths.
    """
    if slots <= 0 or any(i < 0 or i >= slots for i in signatures):
        raise ValueError("invalid primitive slots")
    if correct and bits is None:
        raise ValueError("correcting rounding errors requires quantization")

    def token(i):
        if i < 0:
            return f"copy-{-i - 1}"
        if i not in signatures:
            raise ValueError(f"missing signature for call {i}")
        return _symbol(i)

    words = [
        Word(_symbol(i), signatures.get(i, ""), 0, (), False) for i in range(slots)
    ]
    paths = ((task, [token(i) for i in path]) for task, path in examples)
    rows, extra, _ = library.compress_paths(paths, limit, base_words=words)
    state = policy.fit_pcg(
        library.counts(rows), words + library.learned_words(extra), regularization
    )
    if bits is not None:
        x = (
            np.stack([policy.features(t.inputs, t.outputs) for t, _ in rows])
            if correct
            else None
        )
        state = compact_prices.pack(state, bits, calibration=x)
    templates = [(entry["pattern"], entry["word"].args) for entry in extra]
    return Plan(dict(signatures), templates, state)


@dataclass
class Plan:
    """A frozen policy. Supply implementations only when ready to use it."""

    signatures: dict
    templates: list
    state: dict

    def prepare(self):
        """Decode once. The result can be bound repeatedly without training data."""
        state = (
            compact_prices.unpack(self.state) if "payload" in self.state else self.state
        )
        return Planner(self.signatures, self.templates, state)


def _features(inputs, outputs):
    try:
        return policy.features(inputs, outputs)
    except (MachineError, OverflowError, RecursionError):
        return None


class Planner:
    def __init__(self, signatures, templates, state):
        self.signatures = signatures
        self.templates = templates
        self.state = state
        self.slots = len(state["prior"]) - len(templates)
        self.dependencies = [
            {int(k[2:]) for k in library._parts(tree) if isinstance(k, str)}
            for tree, _ in templates
        ]

    def priorities(self, inputs, outputs):
        """Estimate use of each name, counting each dependent template once."""
        x = _features(inputs, outputs)
        z = self.state["prior"] if x is None else compact_prices.logits(self.state, x)
        p = np.exp(z - z.max())
        p /= p.sum()
        scores = p[: self.slots].copy()
        for weight, deps in zip(p[self.slots :], self.dependencies, strict=True):
            for i in deps:
                scores[i] += weight
        return {i: scores[i] for i in self.signatures}

    def bind(self, words, choices):
        """Map any subset of observed IDs to word indices. Keep the full base menu."""
        return self._bind(words, choices, {})

    def bind_candidates(self, words, candidates):
        """Bind unique guesses and share probability equally among tied indices.

        For an observed name with no guesses, share among all words with
        its argument types. Only explicit unique guesses unlock templates.
        """
        if not candidates.keys() <= self.signatures.keys():
            raise ValueError("unknown call")
        menus = defaultdict(list)
        for j, word in enumerate(words):
            menus[word.args].append(j)
        choices, ties = {}, {}
        for i, args in self.signatures.items():
            options = list(dict.fromkeys(candidates.get(i, menus[args])))
            if not options or any(
                isinstance(j, bool)
                or not isinstance(j, (int, np.integer))
                or not 0 <= j < len(words)
                or words[j].args != args
                for j in options
            ):
                raise ValueError(f"incompatible candidates for call {i}")
            if i in candidates and len(options) == 1:
                choices[i] = options[0]
            else:
                ties[i] = options
        return self._bind(words, choices, ties)

    def _bind(self, words, choices, ties):
        if len(words) != self.slots or not choices.keys() <= self.signatures.keys():
            raise ValueError("wrong vocabulary size or unknown call")
        known = {}
        for i, j in choices.items():
            if not 0 <= j < len(words) or words[j].args != self.signatures[i]:
                raise ValueError(f"incompatible binding for call {i}")
            known[_symbol(i)] = words[j]
        active = [
            i for i, deps in enumerate(self.dependencies) if deps <= choices.keys()
        ]
        extra = [
            library._invent(self.templates[i], j, known) for j, i in enumerate(active)
        ]
        return Bound(self, choices, active, [*words, *extra], ties)


class Bound:
    """Callable search policy with an executable menu in words."""

    def __init__(self, planner, choices, active, words, ties=None):
        self.words = words
        self.state = planner.state
        self.slots = planner.slots
        self.keep = np.r_[np.arange(self.slots), np.array(active, int) + self.slots]
        self.source = np.array(list(choices), int)
        self.target = np.array(list(choices.values()), int)
        self.ties = ties or {}
        assigned = list(choices.keys() | self.ties.keys())
        self.unbound = np.setdiff1d(np.arange(self.slots), assigned)
        self.unused = np.setdiff1d(np.arange(self.slots), self.target)

    def __call__(self, inputs, outputs):
        x = _features(inputs, outputs)
        if x is None:
            return [word.cost for word in self.words]
        z = compact_prices.logits(self.state, x)[self.keep]
        p = np.exp(z - z.max())
        # Aggregate aliases before rounding. Give unassigned actions equal
        # shares of the primitive mass whose meaning is still unknown.
        mass = np.zeros(self.slots)
        np.add.at(mass, self.target, p[self.source])
        if len(self.unused):
            mass[self.unused] = p[self.unbound].sum() / len(self.unused)
        for i, options in self.ties.items():
            mass[options] += p[i] / len(options)
        q = np.r_[mass, p[self.slots :]]
        # With every name assigned, aliases can leave some actions at zero.
        with np.errstate(divide="ignore"):
            price = 2 * (np.log(q.sum()) - np.log(q))
        return np.clip(np.rint(price), 3, 24).astype(int).tolist()
