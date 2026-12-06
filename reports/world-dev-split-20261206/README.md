# World-v3 dev split: the first cells

![tasks solved on the dev split by witness length](figure.png)

Half of `stack_pbe_world_v3` train is held out as a dev set agents may tune on
(owner, 2026-12-06): 258 behaviours, 264 left as fit. The rule and the ids are in
`wandering_light/evals/data/stack_pbe_world_v3/dev_split_v1.json`, written by
`experiments/world_behaviours/dev_split.py`. Argument and decisions:
[world-dev-split (#206)](https://github.com/abhishekraok/wandering-light/issues/206).

Five policies that never saw world data, each through
`uv run python -m wandering_light.solve` (beam 64 x depth 48, guard `both`,
library on), `UltraDesk` CPU, one process per cell:

| cell | trained on | 1-20 ops (43 tasks) | 21-100 (54) | 101+ (161) | solved of 258 | memorised | executions |
|---|---|---:|---:|---:|---:|---:|---:|
| `best` (`staged-s0-e3`) | v4 staged witnesses | 9 | 2 | 0 | **11** | 5 | 93,466,192 |
| `staged-s1-e3` | the same, seed 1 | 9 | 2 | 0 | **11** | 2 | 96,881,729 |
| `staged-s2-e3` | the same, seed 2 | 9 | 2 | 0 | **11** | 3 | 98,007,640 |
| `novelty-m2-s0-c3` | its own goals; the start policy of novelty-reduction (#171) M3 | 6 | 0 | 0 | **6** | 1 | 97,132,137 |
| `novelty-m3-control-c3` | its own goals; three cycles later, control branch, seed 0 | 9 | 0 | 0 | **9** | 2 | 97,956,962 |

- **Seeds agree on the count and disagree on the tasks.** The three seeds of
  the pinned recipe tie at 11; any two share 9 or 10 solved tasks and differ by
  1 or 2 each way (union 14, intersection 9). That is disagreement between
  baseline seeds, not a threshold a gain must clear: judge a change against the
  same seed, task by task.
- **Nothing over 100 ops is solved, and 2 of 54 in the middle band.** Both
  middle-band solves have a 35-op witness and a 12-op found program
  (`codearc-718`, `mbpp-161`); a third seed solves `mbpp-66` (23 ops).
- **The novelty-loop policy goes 6 to 9 with nothing lost** (`mbpp-234`,
  `mbpp-257`, `mbpp-35` gained; `mbpp-35` is solved by no staged seed). Every
  one of its solves has a witness of 8 ops or fewer. One seed, not registered,
  and a readout the loop was not built for: its goals are random programs of at
  most three 8-op segments.

Caveats:

- Held-out graded (a median 21 held-out examples a task), not draw-tested.
- Clocks are contended and not reported as costs: cells ran two at a time and
  `best` overlapped a lint and test run. Summed task clocks were 641 / 802 /
  761 / 570 / 1,207 s in table order; compare executions.
- `best` ran at `4fd4a48` with the split script uncommitted and the solver
  code unchanged; the other cells at `e017ffc`.
- These five runs predate `solve` recording a digest of its task file and a
  dirty flag (`tasks_sha256: null`, `dirty: null` in `cells.json`). Each run's
  rows match the payload, in order, by behaviour id and witness length
  (`payload_check: "ids and lengths"`); the examples were not re-checked. The
  payload was written before the first cell started and has not been rewritten.
- No policy has been trained on fit alone, so the arms that trained on world
  data (#134, #161, #162) have no dev number. Training rows are chosen in
  `experiments/compute_optimal_mark28.py`'s `split_tasks`, which now leaves the
  dev behaviours out (0 of 258 in fit, against 223 before);
  `WL_FULL_WORLD_TRAIN=1` restores the old row set to reproduce those arms.
  The frame gate's commitment counts (`frame_gate.py`) follow the same switch.
  A run directory from before the split can also hold caches built from all of
  train (the inverse-dynamics `triples.pkl`, for one): start a fresh run
  directory rather than resume an old one.
- **A system that searches macros gets some dev tasks from its vocabulary.**
  11 of the 258 dev witnesses are a single macro (`popcount`, `digit-sum`,
  `gcd`, `pow`, `bisect-right`, `inversions`, `highest-pow2`,
  `base-digit-sum`, `mod`), 7 of them over 100 ops, and 6 of the 11 use a
  macro that also occurs in a fit witness. The five cells here search
  `mark-28` ops and solve none of the 11. Report them separately for any
  macro-action system; the split was landed as carved (owner, 2026-12-06).
  A run directory from before the split still holds full-train snapshots, and
  `world_arm.py` and `macro_arm.py` warn when they skip over them.
- The dev split was not checked against the unmerged synthetic corpus of
  large-scale-stack-pbe (#188).

Run directory: `checkpoints/world-dev-split-20261206` in the main checkout
(payloads, one `solve --json` per cell, `run_cells.sh`). `cells.json` and the
figure are built by `experiments/world_behaviours/dev_cells.py`.
