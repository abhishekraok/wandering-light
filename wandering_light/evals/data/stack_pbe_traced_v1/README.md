---
license: cc-by-nc-4.0
configs:
- config_name: default
  data_files:
  - split: dev
    path: stack_pbe_traced_v1_dev.jsonl.gz
  - split: train
    path: stack_pbe_traced_v1_train.jsonl.gz
  - split: test
    path: stack_pbe_traced_v1_test.jsonl.gz
---

# `stack_pbe_traced_v1`

Programming-by-example tasks cut out of Python reference solutions. A task is
the solution's arguments and one value the solution computes on the way to its
answer, on up to 40 inputs. Each task has a Python expression over the
arguments (`a0`, `a1`, …) that reproduces the value on every input, and
`steps` counts the applications in it (calls, operators, subscripts,
comprehension clauses): the reference's count, an upper bound on the shortest
program.

| Split | Tasks | Use |
|---|---|---|
| `dev` | 600, 100 per step band (0–1, 2, 3, 4–5, 6–8, 9+) | tune on it; train nothing on it |
| `train` | 2,344 | training; no solution here, or copy of one, also gave a `dev` or `test` task |
| `test` | 300, 50 per step band | locked: confirm a result tuned on `dev` once; never tune or train on it |

Rows are `wandering_light.stack_pbe` task records with six shown examples and
the rest held out. `summary` is the Python expression; `tags` are the source
dataset, `traced`, the family (`hand-written`, `codeio`, `kodcode`) and
`steps-N`. There are no mark-28 witness programs: `program` is empty.

Baseline on `dev`, the repository's pinned recipe
(`python -m wandering_light.solve`, beam 64 × depth 48, CPU): **89 of 600**,
39 / 25 / 12 / 8 / 4 / 1 per 100 across the six bands.

`test` was carved out of the 2,867-task training split of the first revision
(`50a239f4`) by the rule `dev` was chosen by; 223 more training tasks that share a
source solution with a `test` task left training with it
(`experiments/traced_values/carve_test.py`). Programs searched or trained on
before the test carve may have seen `test` tasks.

The tracked `manifest.json` pins the payloads and records how they were built
(`experiments/traced_values/`). A world-v3 eval task is in neither split and a
world-v3 dev task is not in `train`: the same expression, or one that gives the
same outputs on that task's examples. Values a world-v3 solution only passes
through on the way, such as `len(a0)`, are kept. See
https://github.com/abhishekraok/wandering-light/issues/207.

## Sources and licence

**CC BY-NC 4.0 for the set as a whole, because the KodCode-derived tasks are:
non-commercial use only, with attribution.** A task's first tag names its
source.

| Family | Source | Licence |
|---|---|---|
| `hand-written` | [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp), [CodeARC](https://huggingface.co/datasets/anjiangwei/CodeARC-Problems), [LeetCodeDataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset) | CC BY 4.0, Apache-2.0, Apache-2.0 |
| `codeio` | [CodeI/O PyEdu raw](https://huggingface.co/datasets/hkust-nlp/CodeIO-PyEdu-Reasoning-Raw) | ODC-By |
| `kodcode` | [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1) | CC BY-NC 4.0 |
