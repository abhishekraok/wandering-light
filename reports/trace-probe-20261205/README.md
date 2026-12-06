# Would tracing popular libraries give realistic training programs? (trace-library-data #204)

| question | answer | where |
|---|---|---|
| Does tracing a library's own tests give multi-step programs? | **No.** 36,491 traced calls across toolz, more-itertools and funcy hold 5 distinct chains of three or more calls, one of which carries data. | `libs/summary.txt` |
| Does it give per-function examples? | Yes. 120 of more-itertools' 161 functions have calls on ints and int lists only, 10,323 calls. | `libs/summary.txt` |
| How long is real code when library calls are the ops? | Median **7 applications** per world-v3 reference solution, against 20 tokens in macro form and 136 `mark-28` ops. Operators are 73% of the applications. | `solutions/summary.txt` |
| Is there volume without tracing? | Yes. KodCode-V1 (487,432 problems with solution and tests, CC-BY-NC) and CodeI/O (about 455K functions with generated inputs, ODC-By). | [survey](https://github.com/abhishekraok/wandering-light/issues/204#issuecomment-7453423818) |

The argument, definitions and biases are on the issue: [library tests](https://github.com/abhishekraok/wandering-light/issues/204#issuecomment-7453436700), [reference solutions](https://github.com/abhishekraok/wandering-light/issues/204#issuecomment-7454164607).

## Library tests (`libs/`)

`tracer.py` is a pytest plugin that wraps a library's public functions and records each call's arguments, result and caller. `run.sh <lib>` runs the library's tests and doctests under it from a pinned shallow clone (toolz 1.2.0, more-itertools v11.2.1, funcy 2.1; Python 3.12, pytest 8.3.4); `analyze.py` builds the table in `summary.txt`.

| | toolz | more-itertools | funcy |
|---|---:|---:|---:|
| test items | 269 | 934 | 219 |
| traced calls | 1,072 | 33,935 | 1,484 |
| int-only calls | 145 (14%) | 10,323 (30%) | 95 (6%) |
| chains of test-made calls, size 1 / 2 / 3 / 4+ | 600 / 12 / 1 / 2 | 21,211 / 44 / 1 / 0 | 596 / 31 / 0 / 1 |
| distinct internal call trees of 3+ calls | 3 | 23 | 83 |

## Reference solutions (`solutions/`)

`probe.py` loads the 732 in-domain MBPP, CodeARC and LeetCode reference solutions the world-behaviours loaders accept, runs each on its tests in a capped subprocess (`trace_child.py`) and counts applications statically and as executed. 724 execute.

| set | n | applications | macro form | `mark-28` | straight-line pipeline |
|---|---:|---:|---:|---:|---:|
| all world-v3 | 564 | 7 | 20 | 136 | 38% |
| MBPP | 275 | 7 | 15 | 120 | 36% |
| CodeARC | 226 | 7 | 22.5 | 163 | 47% |
| LeetCode | 63 | 10 | 29 | 131 | 21% |

## Caveats

- The probes were written and run by subagents in one evening; the tables were regenerated from the saved traces, the scripts were not reviewed line by line.
- Chains are matched by object identity, which misses data passed through `list()` or `sorted()` and all scalar results; a value-equality pass adds 7 chains of size 2.
- Downstream code that uses these libraries was not traced.
- The scripts ran from `checkpoints/trace-probe-20261205/` in the main checkout, which also holds the raw traces (20 MB), the cloned sources and `per_solution.jsonl`; paths in the scripts' docstrings refer to that directory.
