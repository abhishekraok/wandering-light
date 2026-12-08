# Traced values: a dev set graded by Python steps, and a training set

![Dev solve rate and training supply by Python steps](figure.png)

The pinned recipe solves **86 of 600** dev tasks, falling from 38 per 100 at
0–1 Python steps to 1 per 100 at nine or more. 3,022 tasks are left for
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
| training tasks | 534 | 802 | 547 | 712 | 339 | 88 | 3,022 |

A task is the arguments of a Python reference solution and one value the
solution computes on the way to its answer. "Steps" are the calls, operators,
subscripts and comprehension clauses in the Python expression that reproduces
the value from the arguments alone. 27 more dev tasks got a program that fits
the six shown examples and fails the held-out ones; they count as unsolved.

## How it was built

| Stage | Hand-written | CodeI/O | KodCode | All |
|---|---|---|---|---|
| solutions traced | 642 | 7,659 | 29,184 | 37,485 |
| values kept by the value filters | 2,648 | 19,872 | 176,508 | 199,028 |
| with an expression over the arguments | 779 | 3,505 | 38,476 | 42,760 |
| dev tasks | 154 | 217 | 229 | 600 |
| training tasks | 112 | 502 | 2,408 | 3,022 |

Hand-written means MBPP, CodeARC and LeetCode solutions that are outside
world-v3 (164) or were rejected there for their output type (478). The 42,760
graded values are 4,093 distinct expressions: 27 are left out because a
world-v3 eval solution computes the same expression, 444 because their solution
also gave a dev task, and the rest are the 3,622 tasks. Dev and training share
no source solution. 31 dev and 57 training tasks share an expression with a
value of a world-v3 training-half solution.

```
RUN=checkpoints/traced-values-20261207          # in the main checkout
HF_HUB_OFFLINE=1 uv run --with 'datasets>=4.0' python experiments/traced_values/sources.py $RUN
uv run python experiments/traced_values/trace_values.py $RUN
uv run python experiments/traced_values/carve.py $RUN            # --publish uploads to the Hub
uv run python -m wandering_light.solve wandering_light/evals/data/stack_pbe_traced_v1/stack_pbe_traced_v1_dev.jsonl.gz --json $RUN/best-dev.json
uv run python experiments/traced_values/figure.py $RUN/best-dev.json reports/traced-values-20261207
```

The payloads are on the Hub, private
(`abhishekraok/wandering-light-stack-pbe-traced-v1`); the manifest that pins
them is `wandering_light/evals/data/stack_pbe_traced_v1/manifest.json`. The run
directory holds the downloaded sources (`raw/`, with `SHA256SUMS`), every
traced and graded value, and the solver's output (`best-dev.json`, clean
`e5d029c`, 1,443 s on a contended CPU).

## Limits

- Steps are the reference's count in Python, not a `mark-28` length. No task
  has a witness program, so a solve is held-out graded with no draw audit.
- Two expressions are one task only when they are the same text up to the
  names of bound variables. Equivalent expressions written differently are
  separate tasks, and can sit on both sides of the split.
- KodCode is written by GPT-4o and carries CC BY-NC 4.0, so the set as a whole
  does. It is 80% of the training tasks.
- A solution that runs longer than a second per call gets fewer examples, and
  how many depends on the machine's load. A second trace can differ in those
  tasks' examples; the manifest pins the published files.
- The baseline ran before huge-int-encode-crash (#208, the solver died on an
  integer over 4,300 digits) reached this branch, with
  `PYTHONINTMAXSTRDIGITS=0` as the workaround.
