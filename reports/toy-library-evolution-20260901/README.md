# Toy picture of library evolution under #95 and #96

Date: 2026-09-01 · toy data, not the stack machine · `experiments/toy_library_evolution.py`

**Interactive:** open [`index.html`](index.html) in a browser. It runs the same
three policies in-page (a line-for-line port, checked against the Python run
to 1e-15 on the embedded corpus): scrub rounds, hover targets and macros, pin a
task, read every candidate's verdict per round, and rerun with a different
depth cap, seed or mining parameters.

A mental-model check for define-cost-to-clear (#95) and highway-construction
(#96): what happens, round by round, when macros mined from authored witnesses
are added to the basis and BFS at depth 5 is the solver.

## The toy

States are points on the integer half-plane; `y` is stack depth, `x` is
progress. Four primitives move one cell (N push, S pop, E/W transform). S is
guarded by `y >= 1`, so a macro that dips `m` cells is guarded by `y >= m` —
the analogue of a macro inheriting a stack-effect guard. Every task starts at
`(0, 1)` and names a target point, so all tasks draw from one origin. Witnesses
are authored: 2–8 hidden idioms concatenated with noise (median 29 ops), not
shortest programs. Cost is fuel: a macro charges the primitive steps it runs.

Three acceptance policies, same 300 training witnesses and 150 validation tasks:

| policy | rank candidates by | accept iff |
|---|---|---|
| search-cost estimate (#96) | hops saved | `sum_w b_eff^d'` falls |
| mdl (#41) | digram frequency | description length falls |
| measured pair gate (#95) | hops saved | measured (coverage, cost) passes lexicographically |

## Result

| policy | macros | `b_eff` | coverage at depth 5 | fuel per covered task |
|---|---:|---:|---:|---:|
| none | 0 | 3.8 | 4% | 77 |
| search-cost estimate | 7 | 10.5 | 69% | 2,645 |
| measured pair gate | 12 | 15.8 | 100% | 7,792 |
| mdl | 28 | 31.3 | 100% | 14,894 |

![evolution](evolution.png)
![metrics](metrics.png)
![one task](one_task.png)

## What the toy says about the mental model

- **Reach is the whole benefit.** The depth-5 ball grows from 50 states to
  ~900, coverage follows it, and every step costs more fuel per task. Tasks
  already covered at round 0 get dearer at first (77 → 200 fuel), then cheaper
  once a long macro makes them one or two hops. Not monotone either way.
- **The closed-form estimate stops early.** `sum_w b_eff^d'` is exponential in
  `d'`, so the longest witnesses dominate it. Once they are compressed, raising
  `b_eff` for everyone outweighs any further exponent gain, and it converges at
  69% coverage while the measured gate keeps accepting to 100%. It is a proxy
  for unbounded BFS cost, not for depth-capped coverage.
- **The lexicographic gate cannot fail on coverage here.** Adding a macro
  never loses reach, so "coverage rose" passes anything that reaches one more
  target, whatever it costs. Cost per covered task rose 100x from baseline
  under every policy. The "≥ 2x cheaper" gate in #96 needs a fixed task set to
  be comparable; on the six tasks covered at baseline the toy's answer is
  "about the same".
- **Certified in `L` is not the compressed witness.** In `one_task.png` BFS
  finds 5 hops where the tokenized witness has 7; the dotted proxy "witness
  `d' <= 5`" undercounts coverage throughout.
- **MDL did not degenerate here** the way #41 did: with six regular idioms it
  composes digrams into the long ones. It still paid 28 macros and twice the
  fuel per task for the same coverage the measured gate got at 12.
- **Guards barely bite in the toy** (`b_eff ≈ |L| − 0.2`); on `mark-28` they
  take 28 ops to a `b_eff` of 23. The real substrate should sit further below
  `|L|` than these curves.

Reproduce:

```
uv run --extra experiments python experiments/toy_library_evolution.py \
    --report-dir reports/toy-library-evolution-20260901
```
