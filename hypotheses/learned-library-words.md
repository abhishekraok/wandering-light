# Can the search learn its own library words?

## Registration · December 12, 2026

A fast native beam over the 28 mark-28 ops solves 14.8% of traced dev
(`native0` on branch `codex/traced-stack-dsl`); the same kind of search with the
133 authored macros of `experiments/world_behaviours/macros.txt` solves 30.8%
(`author0`). Those macros were written by coding agents. The question is how
much of that gain the system earns without them: mine words only from programs
its own search found on traced train, add them as actions, search again, repeat.

Earlier attempts priced words by description length and estimated the
branching cost ([basis growth](basis-growth-mdl.md),
[macro libraries](macro-libraries-for-v4-search.md)). Here the number of words
is chosen by its **measured** effect on a train slice at a fixed time budget.

### Engine and budget

One engine for every arm: the policy-off native beam of
`codex/traced-policy-paired` (9688538), copied to
[`experiments/learned_words/beam.cpp`](../experiments/learned_words/beam.cpp)
with the word count made a runtime argument and the policy costs removed. Its
code review's first fix (a full VM table ends the search) is already in that
commit as its own termination, `arena`; the driver
[`run.py`](../experiments/learned_words/run.py) catches errors per task, grades
in the worker with a 20 s alarm and logs each task before grading it. The beam
picks by stack distance on four probe examples, keeps one slot per probe-stack
tuple, samples the last eighth of the beam by a seeded path hash, stops at 18
actions, and returns the first program that fits all shown examples. Grading is
`stack_pbe_eval.grade` on the held-out examples.

- 1.5 s per task (the paired record's setting), seed 0, eight workers pinned to
  CPUs 0–7 under the 12 GiB cap.
- Width: each arm gets its own width from {256, 1,024, 4,096}, chosen on the
  tuning slice (for arms 2 and 4 jointly with the word count). I first wrote a
  single width for all arms, maximising the mean of arms 1 and 3; the sweep
  below showed their best widths differ (arm 1 at 4,096, arm 3 at 256, where
  it is 4.5 points better than at 4,096), so before committing this file and
  before any mining I changed to a per-arm width. The time budget, not the
  width, is the matched quantity. Arm 1: **4,096**. Arm 3: **256**.

| tuning slice (291), solved | 256 | 1,024 | 4,096 | 16,384 |
|---|---|---|---|---|
| arm 1, 28 ops | 33 (11.3%) | 46 (15.8%) | **51 (17.5%)** | 37 (12.7%) |
| arm 3, 28 ops + 133 macros | **84 (28.9%)** | 71 (24.4%) | 71 (24.4%) | 71 (24.4%) |

  At 1,024 and wider the authored beam rarely finishes depth 3 in 1.5 s (mean
  depth 2.8), so its result stops depending on width. Many fits memorise: 31
  of arm 1's 82 and 62 of arm 3's 146 shown-example fits fail held-out.
  Evidence: `tune-{none,authored}-w*.json` in the run directory.

### Splits

- **Tuning slice**: the 291 train tasks of the paired record (task families,
  the behaviour before `@` without `_I`/`_C`, whose SHA-256 first byte is below
  32). Every choice is made here.
- **Mining split**: the other 2,053 train tasks. Words are mined only from
  programs found here, so the tuning slice measures words on families they were
  not mined from.
- **Dev** (600) is read once per arm after this file is committed. Test is not
  opened.

### Arms

1. **No words**: the 28 ops.
2. **Learned words**: round 0 searches the mining split with the 28 ops. Round
   k mines the cumulative corpus (the shortest graded program per mining task
   over rounds 0..k−1), picks the number of words N from {8, 16, 32, 64, 128}
   (capped at what was mined) and the width by tuning-slice solve rate, ties
   to smaller, then
   searches the mining split with that library to grow the corpus. Stop when a
   round adds less than one point on the tuning slice over the best earlier
   round, or after four rounds. The dev library is the round with the best
   tuning rate, earlier on ties. No authored macro and no program found with
   one enters this arm.
3. **Authored words**: the 28 ops and the 133 macros. Reference ceiling.
4. **Diagnostic, witness words**: the same mining and N rule applied once to
   the 1,911 verified witnesses of
   `checkpoints/traced-stack-dsl-20261208/expert-labels/` (tuning-slice tasks
   dropped). Those witnesses were found with the authored macros, so this arm is
   not clean; it separates a weak mining rule from thin bootstrap data.

**Mining rule** (`run.mine`): greedy compression. Count every contiguous
fragment of 2–6 tokens (at most 24 base ops) by the number of distinct task
families containing it; name the fragment with the largest
families × (tokens − 1), at least two families, skipping an expansion already
named; replace its occurrences so later words can contain it; repeat up to 128
words. Words are numbered in the order chosen, so "N words" is the first N.

### Readout and prediction

Headline: share of the dev gap that arm 2 closes,
(arm 2 − arm 1) / (arm 3 − arm 1), overall and by trace-step band (0–1, 2, 3,
4–5, 6–8, 9+), with tuning-slice and mining-split solve rate by round.

**Prediction: under a quarter (about 10–20%).** The 28-op search mostly finds
short stack and arithmetic programs, so its frequent fragments are plumbing
(`swap drop`, `dup mul`). The authored gain likely comes from control words
(`sum`, `len`, `max`, quotation-plus-combinator) that a 28-op beam rarely
completes, so they cannot be mined from its output. Iteration might reach a few.
I expect arm 4 to close well over half the gap.

- **Under a quarter**: the system cannot yet earn the library from its own
  search at this budget. If arm 4 closes over half, the bottleneck is the
  bootstrap data, not the rule (next: better first-round search, or mining from
  near-misses). If arm 4 is also under a half, the rule is the bottleneck.
- **A quarter to a half**: self-mining earns a real share; worth more rounds or
  a larger corpus.
- **Over a half**: most of the authored gain is learnable from the system's own
  successes; the authored library is mostly a shortcut.
- If arm 2 is below arm 1 by more than the noise floor, mined words cost more
  branching than they save.

**Noise floor.** Same-seed repeats of arms 1 and 3 on the tuning slice at their
chosen widths (train), and a same-seed repeat of the final arm 2 on dev after the arm
reads. Load average recorded at the start and end of every run.

**Limits known now.** One seed; 1.5 s per task is load-sensitive. Choosing N
and width as the best of up to fifteen cells on 291 tasks inflates the tuning-slice gain the stop rule
reads, by a point or two; dev is unaffected. The engine's VM uses 64-bit
integers, lists of at most 192 items and 2,048 fuel per word, so some tasks are
out of reach for every arm.

### Settings frozen before the dev reads · December 12, 10:05 am PT

Everything below was chosen on train; dev has not been opened.

| arm | words | width | tuning slice (291) |
|---|---|---|---|
| 1, 28 ops | none | 4,096 | 51 (17.5%) |
| 2, learned (round 3) | first 64 of `arm2-r3-words.json` | 4,096 | 86 (29.6%) |
| 3, authored | 133 macros | 256 | 84 (28.9%) |
| 4, witness-mined | first 128 of `arm4-words.json` | 256 | 79 (27.1%) |

Arm 2 rounds (tuning rate is the best of the N × width grid in that round):

| round | corpus (mining tasks) | chosen N, width | tuning slice | mining split (2,053) |
|---|---|---|---|---|
| 0 | none | 0, 4,096 | 17.5% | 19.9% (408) |
| 1 | 408 | 128, 1,024 | 25.1% | 27.0% (554) |
| 2 | 570 | 64, 4,096 | 28.9% | 29.8% (611) |
| 3 | 641 | 64, 4,096 | 29.6% (+0.7, stop) | not run |

**Machine load moved during the train phase.** From 9:15 am another agent's
eight-worker job ran on CPUs 8–15 (the other four physical cores), with an
unpinned index build and a browser competing for 0–7; the one-minute load
average went from about 5 to about 25. A same-setting repeat at 10:00 am under
that load solved 69 (arm 3) and 42 (arm 1) of 291, against 84/86 and 51/51 at
load 5–8. Rounds 2 and 3 ran under the high load and rounds 0 and 1 under the
low one, so the round-to-round gains on train are, if anything, understated;
the within-round choices compare cells under similar load. The dev reads run
back to back, with the arm-2 repeat last to show drift.
