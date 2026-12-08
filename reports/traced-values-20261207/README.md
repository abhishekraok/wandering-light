# Traced values: a dev set graded by Python steps, and a training set

![Dev solve rate and training supply by Python steps](figure.png)

The pinned recipe solves **86 of 600** dev tasks, falling from 38 per 100 at
0–1 Python steps to 1 per 100 at nine or more. 2,744 tasks are left for
training. The record is
[hypotheses/traced-library-data.md](../../hypotheses/traced-library-data.md);
the owner-facing map of every task is the
[Traced Values Atlas](https://claude.ai/artifact/BvUtKQouYy2Gn999QHv9pU).

| Python steps | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ | all |
|---|---|---|---|---|---|---|---|
| dev solved | 38/100 | 23/100 | 12/100 | 8/100 | 4/100 | 1/100 | **86/600** |
| of those, from the library | 5 | 2 | 2 | 1 | 0 | 0 | 10 |
| hand-written | 18/34 | 9/34 | 3/34 | 1/34 | 1/17 | 0/1 | 32/154 |
| CodeI/O | 11/33 | 5/33 | 2/33 | 1/33 | 0/42 | 0/43 | 19/217 |
| KodCode | 9/33 | 9/33 | 7/33 | 6/33 | 3/41 | 1/56 | 35/229 |
| training tasks | 475 | 723 | 497 | 655 | 321 | 73 | 2,744 |

A task is the arguments of a Python reference solution and one value the
solution computes on the way to its answer. "Steps" are the calls, operators,
subscripts and comprehension clauses in the Python expression that reproduces
the value from the arguments alone, each distinct computation counted once. 27 more dev tasks got a program that fits
the six shown examples and fails the held-out ones; they count as unsolved.

## How it was built

| Stage | Hand-written | CodeI/O | KodCode | All |
|---|---|---|---|---|
| solutions traced | 642 | 7,659 | 29,184 | 37,485 |
| values kept by the value filters | 2,648 | 19,952 | 176,537 | 199,137 |
| with an expression over the arguments | 779 | 3,514 | 38,478 | 42,771 |
| dev tasks | 154 | 217 | 229 | 600 |
| training tasks | 87 | 447 | 2,210 | 2,744 |

Hand-written means MBPP, CodeARC and LeetCode solutions that are outside
world-v3 (164) or were rejected there for their output type (478). The 42,771
graded values are 4,092 distinct expressions. Three kinds are left out, and the
rest are the 3,344 tasks:

- 90, from both splits, because they are a value of a world-v3 eval solution;
- 182, from training, because they are a value of a world-v3 dev solution
  (nothing is trained on world-v3 dev). 57 dev tasks are such values too;
- 476, from training, because their solution, or a copy of it, also gave a dev
  task. A copy is the same code once layout, comments and docstrings are set
  aside, or KodCode's two forms (`_I`, `_C`) of one question.

A task is a world-v3 value when it has the value's expression, or when its
expression, run on every input the value was traced on, gives the value's
outputs (`a0 ** 3` is world-v3's `a0 * a0 * a0`). 49 dev and 104 training tasks
are, in that sense, values of world-v3 training-half solutions.

```
RUN=checkpoints/traced-values-20261207          # in the main checkout
HF_HUB_OFFLINE=1 uv run --with 'datasets>=4.0' python experiments/traced_values/sources.py $RUN
uv run --with sortedcontainers python experiments/traced_values/trace_values.py $RUN
uv run python experiments/traced_values/carve.py $RUN            # --publish uploads to the Hub
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
  uv run python -m wandering_light.solve wandering_light/evals/data/stack_pbe_traced_v1/stack_pbe_traced_v1_dev.jsonl.gz --json $RUN/best-dev.json
uv run python experiments/traced_values/figure.py $RUN/best-dev.json reports/traced-values-20261207
```

The tracer runs each downloaded solution, and the carve each expression, in a
bubblewrap sandbox: no network, a read-only filesystem, the home directory and
the checkout hidden. The solve runs under the
memory cap that stack-machine-quotation-growth (#172, generated stack programs
can grow without bound) calls for.

The payloads are on the Hub, private
(`abhishekraok/wandering-light-stack-pbe-traced-v1`); the manifest that pins
them is `wandering_light/evals/data/stack_pbe_traced_v1/manifest.json`. The run
directory holds the downloaded sources (`raw/`, with `SHA256SUMS`), every
traced and graded value, and the solver's output (`best-dev.json`).

This is the fourth carve. Two Codex reviews (`codex-review-1.md`,
`codex-review-2.md` in the run directory) found what the earlier ones let
through:
- copies of one solution on both sides of the split;
- world-v3 dev values in training, first by expression and then by behaviour;
- downloaded code run without a sandbox;
- a step count that changed with bound-variable names.

The first carve's traces and baseline are in `first-carve/`. The second and
third carves' payloads are in `payloads-second-carve/` and
`payloads-third-carve/`, and the second's baseline is
`best-dev-second-carve.json`. Its 86/600 matched the first carve's verdict for
verdict on the 599 dev tasks they share.

## Limits

- Steps are the reference's count in Python, not a `mark-28` length. No task
  has a witness program, so a solve is held-out graded with no draw audit.
- Two expressions are one task only when they are the same text up to the
  names of bound variables. Equivalent expressions written differently are
  separate tasks, and can sit on both sides of the split. Only world-v3 values
  are checked by behaviour.
- Of several expressions with the same values in one solution, only the one
  with the fewest steps before inlining is graded. When that one does not
  reduce to the arguments, the values are lost even if another would have.
- KodCode is written by GPT-4o and carries CC BY-NC 4.0, so the set as a whole
  does. It is 80% of the training tasks.
- A solution that runs longer than a second per call gets fewer examples, and
  how many depends on the machine's load. A second trace can differ in those
  tasks' examples; the manifest pins the published files.
- Copies of a solution are found by code text and by KodCode's question id.
  The same solution rewritten with other names is a different solution here.
