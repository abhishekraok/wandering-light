# Would tracing popular libraries give realistic training programs? (trace-library-data #204)

| question | answer | where |
|---|---|---|
| Does tracing a library's own tests give multi-step programs? | **No.** In 36,491 recorded calls across toolz, more-itertools and funcy, a result flows through three calls in a row **once**: `iterate -> extract -> take`, on ints. | `libs/summary.txt` |
| Does it give per-function examples? | Yes. 101 of more-itertools' 161 functions have calls on ints and int lists only (120 if a callable argument is allowed), 10,323 calls. | `libs/summary.txt` |
| How long is real code when library calls are the ops? | Median **7 applications** per world-v3 reference solution, against 20 tokens in macro form and 136 `mark-28` ops. Operators and subscripts are 55% of the applications. | `solutions/summary.txt` |
| Is there volume without tracing? | Yes. KodCode-V1 (487,432 problems with solution and tests, CC-BY-NC) and CodeI/O (about 455K functions with generated inputs, ODC-By). | [survey](https://github.com/abhishekraok/wandering-light/issues/204#issuecomment-7453423818) |

The argument, definitions and biases are on the issue: [library tests](https://github.com/abhishekraok/wandering-light/issues/204#issuecomment-7453436700), [reference solutions](https://github.com/abhishekraok/wandering-light/issues/204#issuecomment-7454164607), [corrections](https://github.com/abhishekraok/wandering-light/issues/204#issuecomment-7454906423).

## Library tests (`libs/`)

`tracer.py` is a pytest plugin that wraps a library's public functions and records each call's arguments, result and caller. `run.sh <lib>` runs the library's tests and doctests under it from a pinned shallow clone (toolz 1.2.0, more-itertools v11.2.1, funcy 2.1; Python 3.12, pytest 8.3.4); `analyze.py` builds `summary.txt`.

| | toolz | more-itertools | funcy |
|---|---:|---:|---:|
| test items | 269 | 934 | 219 |
| recorded calls | 1,072 | 33,935 | 1,484 |
| calls past the 3,000-per-test cap, not recorded | 0 | 710,982 (5 tests) | 0 |
| int-only calls | 145 (14%) | 10,323 (30%) | 95 (6%) |
| functions with an int-only call (allowing a callable argument) | 27 (35) | 101 (120) | 34 (50) |
| maximal result-to-argument chains among test-made calls, length 1 / 2 / 3 | 600 / 20 / 0 | 21,211 / 44 / 1 | 596 / 31 / 2 |
| distinct chains of 3 | 0 | 1: `iterate -> extract -> take` | 0 real; `del_in -> del_in -> del_in` is reported and is an artefact |
| connected groups of 3+ calls, distinct | 3 | 1 | 1 |
| distinct internal call trees of 3+ calls | 3 | 23 | 83 |

A chain needs each call's result to reach the next call's arguments, matched by object identity. A connected group also counts one result passed to two consumers; toolz's three groups are `compose(compose(...), compose(...))` and none is a chain of three. The funcy chain is false: `test_del_in` passes the same dict to each call and the first two return it unchanged, so identity links them. Matching by value equality as well (`summary-value-edges.txt`) adds chains of two and no chain of three.

## Reference solutions (`solutions/`)

`probe.py` loads the 732 in-domain MBPP, CodeARC and LeetCode reference solutions the world-behaviours loaders accept, runs each on its tests in a subprocess (`trace_child.py`) and counts applications statically and as executed. 724 execute. An application is a named call, an operator or subscript, or one loop, `if` or comprehension clause.

| set | n | applications | macro form | `mark-28` | straight-line pipeline |
|---|---:|---:|---:|---:|---:|
| all world-v3 | 564 | 7 | 20 | 136 | 38% |
| MBPP | 275 | 7 | 15 | 120 | 36% |
| CodeARC | 226 | 7 | 22.5 | 163 | 47% |
| LeetCode | 63 | 10 | 29 | 131 | 21% |

Over the 724, operators and subscripts are 4,116 of 7,435 applications (55%) and named calls 1,505; 30 callables cover 90% of the named calls.

## Caveats

- The probes were written and run by subagents in one evening. The tables were regenerated from the saved traces; the scripts were not reviewed line by line, and three Codex passes found the errors corrected above (chains, the operator share, function coverage).
- The more-itertools counts are for the recorded calls: five tests (prime and factor loops) ran past the cap.
- Identity matching misses data passed through `list()` or `sorted()` and all scalar results.
- The static walk does not enter a local function passed as a callback (`filter(f, xs)`). 9 of the 724 solutions do that, 7 of them classed as pipelines, so the pipeline share is about one point high at most and those solutions' lengths are low.
- `probe.py run` executes dataset reference solutions with no sandbox beyond a subprocess, a time limit and an address-space cap, as `experiments/world_behaviours/extract.py` already does for the same solutions.
- Downstream code that uses these libraries was not traced.
- The scripts ran from `checkpoints/trace-probe-20261205/` in the main checkout, which also holds the raw traces (20 MB), the cloned sources and `per_solution.jsonl`; paths in the scripts' docstrings refer to that directory.
