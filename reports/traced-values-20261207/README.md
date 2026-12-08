# Traced values: a dev set graded by Python steps, and a training set

![Dev solve rate and training supply by Python steps](figure.png)

The pinned recipe solves **89 of 600** dev tasks, falling from 39 per 100 at
0–1 Python steps to 1 per 100 at nine or more. 2,867 tasks are left for
training. The record is
[hypotheses/traced-library-data.md](../../hypotheses/traced-library-data.md);
the owner-facing map of every task is the
[Traced Values Atlas](https://claude.ai/artifact/BvUtKQouYy2Gn999QHv9pU).

| Python steps | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ | all |
|---|---|---|---|---|---|---|---|
| dev solved | 39/100 | 25/100 | 12/100 | 8/100 | 4/100 | 1/100 | **89/600** |
| of those, from the library | 6 | 2 | 1 | 1 | 1 | 0 | 11 |
| hand-written | 18/34 | 10/34 | 3/34 | 1/34 | 1/17 | 0/1 | 33/154 |
| CodeI/O | 12/33 | 5/33 | 2/33 | 1/33 | 0/42 | 0/41 | 20/215 |
| KodCode | 9/33 | 10/33 | 7/33 | 6/33 | 3/41 | 1/58 | 36/231 |
| training tasks | 498 | 780 | 516 | 689 | 316 | 68 | 2,867 |

A task is the arguments of a Python reference solution and one value the
solution computes on the way to its answer. "Steps" are the calls, operators,
subscripts and comprehension clauses in the Python expression that reproduces
the value from the arguments alone, each distinct computation counted once. 28 more dev tasks got a program that fits
the six shown examples and fails the held-out ones; they count as unsolved.

## How it was built

| Stage | Hand-written | CodeI/O | KodCode | All |
|---|---|---|---|---|
| solutions traced | 642 | 7,659 | 29,184 | 37,485 |
| values kept by the value filters | 2,648 | 19,952 | 176,537 | 199,137 |
| with an expression over the arguments | 779 | 3,514 | 38,478 | 42,771 |
| dev tasks | 154 | 215 | 231 | 600 |
| training tasks | 119 | 470 | 2,278 | 2,867 |

Hand-written means MBPP, CodeARC and LeetCode solutions that are outside
world-v3 (164) or left out of its pool though their inputs are in its domain
(478, the group named output-rejected). The 42,771
graded values are 4,092 distinct expressions. Three kinds are left out, and the
rest are the 3,467 tasks:

- 4, from both splits, because they are a world-v3 eval task;
- 150, from training, because they are a world-v3 dev task (nothing is trained
  on world-v3 dev). 33 dev tasks are such tasks too;
- 471, from training, because their solution, or a copy of it, also gave a dev
  task. A copy is the same code once layout, comments and docstrings are set
  aside, or KodCode's two forms (`_I`, `_C`) of one question.

A task is a world-v3 task when its expression, run on that task's examples,
gives the same outputs on at least three and differs on none (`a0 ** 3` against
a world-v3 program that computes `a0 * a0 * a0`). Only the arguments each side
uses count, in any order. Examples too slow to run (a second, 1 GB) are
skipped; the 15 checks with fewer than three left count as matches. 42 dev and
202 training tasks are, in that sense, tasks of world-v3's fit half.

Values a world-v3 solution only passes through on the way, such as `len(arr)`
or `n + 1`, are kept (owner, 2026-12-08): the eval asks for a whole program, and
leaving them out took the 0–1 band's training tasks from 498 to 265.

```
RUN=checkpoints/traced-values-20261207          # in the main checkout
HF_HUB_OFFLINE=1 uv run --with 'datasets>=4.0' python experiments/traced_values/sources.py $RUN
uv run --with sortedcontainers python experiments/traced_values/trace_values.py $RUN
uv run python experiments/traced_values/carve.py $RUN            # --publish uploads to the Hub
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
  uv run python -m wandering_light.solve wandering_light/evals/data/stack_pbe_traced_v1/stack_pbe_traced_v1_dev.jsonl.gz --json $RUN/best-dev.json
uv run --extra experiments python experiments/traced_values/figure.py $RUN/best-dev.json reports/traced-values-20261207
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

This is the seventh carve, the first under the tasks-only rule. Six Codex
reviews (`codex-review-1.md` to `codex-review-6.md` in the run directory) found
what the earlier ones let through; reviews 7 and 8 found nothing that changes
the split:
- copies of one solution on both sides of the split;
- world-v3 dev values in training: first by expression, then by behaviour,
  then world-v3 tasks whose final output no traced expression reaches, then
  values and tasks that differ only in arguments they ignore;
- downloaded code run without a sandbox, then with `/run`, the checkout and
  every installed Python visible;
- a step count that changed with bound-variable names, and counted a chained
  comparison as one step.

The first carve's traces and baseline are in `first-carve/`. Later carves'
payloads are in `payloads-*-carve/`, the final one in `payloads-final-carve/`.
The second carve scored 86/600 (`best-dev-second-carve.json`), the same verdict
as the first on the 599 dev tasks they share; the sixth, which also left out
every value a world-v3 solution computes, scored 77/600
(`payloads-sixth-carve/best-dev.json`).

## Limits

- Steps are the reference's count in Python, not a `mark-28` length. No task
  has a witness program, so a solve is held-out graded with no draw audit.
- Two expressions are one task only when they are the same text up to the
  names of bound variables. Equivalent expressions written differently are
  separate tasks, and can sit on both sides of the split. Only world-v3 tasks
  are checked by behaviour.
- A training task can be most of a world-v3 eval solution without being the
  whole task: only whole tasks are left out.
- Of several expressions with the same values in one solution, only the one
  with the fewest steps before inlining is graded. When that one does not
  reduce to the arguments, the values are lost even if another would have.
- KodCode is written by GPT-4o and carries CC BY-NC 4.0, so the set as a whole
  does. It is 79% of the training tasks.
- A solution that runs longer than a second per call gets fewer examples, and
  how many depends on the machine's load. A second trace can differ in those
  tasks' examples; the manifest pins the published files.
- Copies of a solution are found by code text and by KodCode's question id.
  The same solution rewritten with other names is a different solution here.
- Rebuilding is less safe than this build was. The sandbox caps each process,
  not the whole sandbox; a rebuild replaces the pinned manifest before its
  upload is verified; and `--publish` uploads the card unchanged.
  `codex-review-8.md` lists these. None affects the published files.
