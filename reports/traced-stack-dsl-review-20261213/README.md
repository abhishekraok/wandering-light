# Claude review of `codex/traced-stack-dsl` at `343b4cc`

Written by Claude, December 13, 2026.

**Verdict: the result holds as "far above `BEST` within its wall clock", not as
the branch's records state it. The 59.0% is the best of 16 configurations
scored on dev, most of the ladder below it ran on code that no commit
contains, and CI never runs the engine's tests. No leakage and no path that
accepts a wrong program were found. The branch is not landable as it stands; a
core of 2,500 to 4,000 lines is, after it is measured again.**

**Scope.** The branch is the Codex auto-research run on `stack_pbe_traced_v1`:
6 commits and about 19,900 lines ahead of `main`, local to a Codex worktree
and unpushed, so the `file:line` references in the parts are to that commit
and are not links. Three Opus 5.5 reviewers read it without building, testing
or searching: [the C++ engine](cpp-engine.md), [the 33 library
modules](modules.md), and [the experiments, tests and records](experiments-and-tests.md).
The two headline findings were then checked against the saved run files. The
owner decided on December 12 to keep the branch off `main` for now; this
review is for when that changes. `BEST` is the project's policy-guided beam
(14.8% of dev in 1,272 s); a "routine" is one search procedure in the
portfolio.

## What to trust

| Claim on the branch | Reading after review |
|---|---|
| "59.00% held-out solved" in 778 s | A dev number chosen on dev. `replay-two.json` scores 4 portfolio plans × 4 ways of choosing among candidate programs; the cells run from 56.2% to 59.0% and the frozen system is the top one. Dev also chose which routines are in, their order and their budgets. It reproduces exactly (clean commit, deterministic search), which is not independent confirmation. An unbiased figure needs the locked test split. |
| 30.83% for the beam with the 133 authored macros and no model | The programs are real: they were regraded with the unmodified grader. The code is gone: the run was on a dirty tree, and its `traced_stack_solve.py`, `traced_stack_native.py` and `traced_stack_native.cpp` match no commit. Measure again at whatever lands. |
| The ladder between them | Most rungs ran on uncommitted code. The first-fit baseline moves with routine order (54.2% in one order, 56.2% in the frozen one), and that order was chosen on dev, so most of the "selection gain" is ordering. |
| Beats `BEST` | Holds. The paired run is clean, reproducible and timed fairly. |
| No leakage | Holds. Search workers receive only the shown examples; nothing reads the test payload; every candidate is replayed by the Python interpreter before it is returned, so an engine bug can lose solves and cannot add them. |

## To fix before anything lands

1. **Records.** Say what dev chose, and stop calling 59.00% held-out.
2. **CI.** Six native test files skip when the engine is not built, and CI has
   no build step, so it stays green with the engine broken. The differential
   test against the Python interpreter is 48 short random programs.
3. **A full value arena ends a search and is reported as "exhausted".** The
   counters exist and are never recorded. The 30.83% may be too low for this
   reason.
4. **The candidate chooser.** It was fitted on candidates from a different set
   of routines than the frozen system runs; a routine missing from its table
   silently becomes "canonical"; its hand-set constants arrived in the same
   commit as a dev run; and neither it nor the two-vote fallback has a test.
5. **The per-layer state cap fills in generation order, before ranking**, so
   the advertised beam width overstates the search.
6. **Library modules import from `experiments/`**, with one import cycle.
7. **Several scripts refuse to run on a digest mismatch**, against the
   project's rule to record provenance and not enforce it.

**Checked directly after the three reviews (December 13).** Findings 2, 3 and
6 were confirmed by Claude against the branch at `343b4cc` and the saved run;
findings 4, 5 and 7 rest on the reviewers' reading alone.
- Finding 2: the CI workflow installs, lints and runs `pytest` with no build
  step, no `conftest.py` builds the engine, and six test files carry a
  `skipif` on the built library.
- Finding 3, the recording half: the engine exposes `value_refusals` and
  `stack_refusals`, but none of the 600 rows of `author0.json` carries them,
  and 370 rows say only "exhausted". That a refusal ends the search is the
  reviewer's reading.
- Finding 6: five `traced_stack_*` modules import from `experiments/` (six
  imports).

## Smallest landable pieces

- **The beam with authored macros:** `traced_stack_native.cpp` cut to about
  1,280 lines, `traced_stack_native.py` (831), `traced_stack_vm.py` (141), a
  driver of about 100 lines in place of `traced_stack_solve.py` (903), about
  640 lines of tests, and a CI build step. No weights.
- **The frozen system:** about 11,300 lines of library, 820 of runtime
  experiment code, the frozen configuration with 3.2 MB of weights, and about
  1,950 lines of scripts that document where the weights and the selection
  came from.
- **On neither path:** 9 modules (2,687 lines) and 423 lines of tests.

The learned-words work has its own fast beam (`experiments/learned_words/`,
copied from `codex/traced-policy-paired`; see
[its record](../../hypotheses/learned-library-words.md) for where the code is).
With the same 133 authored macros it solves 29.0% and 32.0% of dev at 250k and
1M attempts a task, so the first piece above may add little beyond it.

## Not covered

No build, test or search was run. The search logic inside the Python callers
of the engine was skimmed, not read line by line; `stack_decoder.py` and the
weight-training scripts were read only for imports and guards. Each part ends
with its own list.
