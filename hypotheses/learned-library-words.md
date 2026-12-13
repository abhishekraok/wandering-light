# Can the search learn its own library words?

**Yes: words the search mines from its own solutions add 7 to 8 points on traced dev. Against the 133 authored macros at equal search work the comparison is inconclusive, with the authored macros 1.3 and 2.5 points ahead (December 12, one seed).** On one C++ beam, 64 words mined only from programs the search found on traced train lift dev from 19.2% to 27.7% at 250k attempts a task, and from 22.0% to 29.5% at 1M. The authored macros reach 29.0% and 32.0%: a lead of 8 and 15 tasks that a paired sign test does not separate from noise (p = 0.54 and 0.23), at about seven times the wall clock (631 s against 86 s; 1,739 s against 244 s). That test does not show the two libraries are equal: the 1M lead is larger than the registered 2-point margin, and nothing here rules out a deficit of that size. The first read, at 1.5 s a task, had the learned words ahead (29.2% against 25.5%); that lead came from the cost of running macros and from machine load, and does not survive equal search work. Long tasks do not move: 2 of 100 at 9+ trace steps in every arm. Mining the same way from the 1,911 expert witnesses reaches 30.2% at 1.5 s, so the bootstrap data is not what limits the learned arm. Registration, frozen settings and both results follow.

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
[`experiments/learned_words/beam.cpp`](https://github.com/abhishekraok/wandering-light/blob/a47e77eda99ac438624439f6afcb2552843c15a2/experiments/learned_words/beam.cpp)
with the word count made a runtime argument and the policy costs removed. Its
code review's first fix (a full VM table ends the search) is already in that
commit as its own termination, `arena`; the driver
[`run.py`](https://github.com/abhishekraok/wandering-light/blob/a47e77eda99ac438624439f6afcb2552843c15a2/experiments/learned_words/run.py) catches errors per task, grades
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

## Result · December 12, 11:09–11:19 am PT

Clean commit `fb97f56`, back to back, arm 2's repeat last. No task errored,
hit the VM table limit or stuck in grading, in any run of the day.

| traced dev, solved of 100 per trace-step band | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ | all 600 | wall | load at start |
|---|---|---|---|---|---|---|---|---|---|
| 1. 28 ops, width 4,096 | 56 | 39 | 22 | 10 | 2 | 2 | 21.8% | 123 s | 4.7 |
| **2. + 64 learned words**, width 4,096 | 68 | 55 | 24 | 17 | 9 | 2 | **29.2%** | 113 s | 12.2 |
| 3. + 133 authored macros, width 256 | 62 | 45 | 30 | 6 | 9 | 1 | 25.5% | 112 s | 19.6 |
| 4. + 128 witness-mined words (diagnostic), width 256 | 70 | 54 | 26 | 19 | 8 | 4 | 30.2% | 113 s | 30.0 |
| 2, same-seed repeat | 68 | 52 | 24 | 17 | 8 | 2 | 28.5% | 118 s | 29.6 |
| gap closed by arm 2, (2 − 1) / (3 − 1) | 2.0 | 2.7 | 0.25 | – | 1.0 | – | **2.0** | | |

Wall is the whole command through grading; every arm is under a tenth of
`BEST`'s 1,272 s. A dash marks a band where arm 3 is not above arm 1.

- **Reading: over a half, as defined, but the ceiling failed.** Arm 2 is
  above arm 3, so the ratio measures little. Paired on dev, arm 2 gains 54 tasks
  over arm 1 and loses 10; against arm 3 it gains 83 and loses 61 (sign test
  p ≈ 0.07). On the tuning slice they tied (86 and 84 of 291). Safe reading:
  the learned words match or beat the authored macros on this engine and
  budget; they clearly beat no words.
- **Where.** Learned words win on short tasks (0–2 steps) and 4–5 steps; the
  authored macros win at 3 steps (30 against 24); both tie at 6–8 and nobody
  solves 9+.
- **Prediction (under a quarter) was wrong.** I expected plumbing words that
  only shorten easy programs. Iteration found control words instead: `w9`,
  `[ 0 mul ] map [ 1 add ] map 0 [ add ] fold`, is list length built from
  map and sum (used by 18 dev solves, 39 train families); `w14`,
  `dup over mul add 1 dup add div`, is x(x+1)/2; `w47`,
  `dup add dup over add dup add add`, multiplies by ten.
- **Bootstrap data is not the limit.** Witness-mined words (arm 4) beat arm 2
  by 6 tasks (39 gains, 33 losses), close to the 4-task repeat difference and
  less than a third of arm 2's gain over arm 1.
- **Why authored macros do worse here.** They are many and some are dear:
  161 actions at width 256 time out on 382 of 600 tasks, and 65 of their 218
  shown-example fits fail held-out (learned: 42 of 217). Their solves are
  longer (median 12 base ops, against 7) because whole macros like `gcd` land
  in one action. Against `author0`'s 30.8% on the Codex engine, this engine's
  authored arm is 11, 7, 10 and 7 tasks behind at 0–1, 2, 4–5 and 6–8 steps.

**Noise floor.** Dev: arm 2's same-seed repeat, run under load 30–37 against
12–20, solved 171 against 175 (0 gains, 4 losses). Train, tuning slice: arm 1
51/51 and arm 3 84/86 at load 5–8; at load 20–26 (another agent's eight-worker
job, an index build and a browser) the same settings fell to 42 and 69. Dev
load rose through the sequence (4.7 to 37), mostly from a browser on CPUs
8–15; arm 3 ran under more load than arms 1 and 2. The repeat under even more
load lost 4 tasks, so load explains a few of arm 3's 22-task deficit, not all.

**Train rounds.** Mining-split solve rate 19.9% → 27.0% → 29.8%; tuning slice
17.5% → 25.1% → 28.9% → 29.6%, stopping at round 3 (+0.7 points, under the
one-point rule). Each round mined 128 words; the grid chose 128, 64, 64.
Round 3's corpus: 641 programs from 527 families, 5,317 base ops. 164 of arm
2's 175 dev solves use a learned word, 53 of its 64 words at least once.

**Deviations.** Per-arm width instead of one width for all, changed after the
width sweep and before mining (in the registration). Six of the eight width-sweep
runs record a dirty tree (the maximum width raised from 4,096 to 16,384,
committed in `b9be05c`); every later run is at a clean commit. The
arm-2 repeat ran last under the highest load, so it bounds load drift rather
than pure timing noise.

**Limits.** One search seed, one budget (1.5 s), one engine; the authored arm
might do better at another width or budget, and its width was chosen on 291
tasks. The gap ratio is undefined in two bands and unstable in all, since arm 3
is not a ceiling. Selecting N and width as the best of 15 cells inflates the
train gains the stop rule read. Words are contiguous fragments with no
arguments; nothing here tests abstraction with holes. Test was not opened.

**Evidence.** `checkpoints/learned-words-20261212/` in the main checkout:
`dev-arm{1,2,3,4}.json` and `dev-arm2-repeat.json` (provenance, summary,
library) with `.rows.jsonl` (per task) and `.time`/`.log`; `figure.png` and
`figure.json` (rates and gap closed by band); `arm2-final.json` (round
history), `arm2-r{1,2,3}-words.json`, `arm4-words.json`; tuning cells
`*-tune-*.json`; launch scripts in `launch/`. Code:
[`experiments/learned_words/`](https://github.com/abhishekraok/wandering-light/tree/a47e77eda99ac438624439f6afcb2552843c15a2/experiments/learned_words/), tests in
[`tests/test_learned_words.py`](https://github.com/abhishekraok/wandering-light/blob/a47e77eda99ac438624439f6afcb2552843c15a2/tests/test_learned_words.py). Figure:
`uv run python -m experiments.learned_words.run report checkpoints/learned-words-20261212/figure "28 ops only=…/dev-arm1.json" …` (full command in
`figure.json`).

**Where the code is.** The beam, the mining driver, the pruning script and their tests are on `main` in [`experiments/learned_words/`](../experiments/learned_words/) and [`tests/test_learned_words.py`](../tests/test_learned_words.py), landed December 13 after the reviews below. The first run's code is commit `a47e77e`, which the code links above point to. Every dev program in the four arms and the repeat was regraded on `main` with the unmodified grader and agrees with the counts above (131, 175, 153, 181 and 171 of 600), and every program is in base ops. The follow-up's code is commit `61add95`, and its six dev reads were regraded the same way (115, 166, 174, 132, 177 and 192 of 600).

**Review (December 13).** Codex reviewed the branch at `61add95` at high effort: five medium and six minor findings, none blocking, kept in the run directory as `codex-review-61add95.md`. Four of the medium ones are failure paths in the driver (ungraded rows counted in denominators, results reused by file name after a changed or interrupted rerun, an attempts budget of zero meaning unlimited). None of them touched these results: no row in the 121 saved result files is ungraded, each of the 40 budget-named result files records the budget in its name, and every dev program was regraded independently and agrees. The fifth is about wording: a paired test that finds no winner does not show a match, so the comparison with the authored macros is now reported as inconclusive. The ten code findings were fixed on the branch at `be195b6` (tests and lint only; no result was rerun). One of them changes a count: results before that commit report the attempts budget plus one. Codex reviewed the fixes six more times that day (the other `codex-review-*.md` files in the run directory, the last at `12dcf66`). Each round found only failure paths in the code the round before had added, so two of those paths were removed instead of repaired: the driver never reuses or overwrites an earlier result (a rerun writes beside it), and mining rounds whose cells graded different task sets stop as inconclusive instead of being ranked. A row with an engine error or a grading timeout is reported as ungraded and left out of the denominator. No result was rerun after these changes; the second step of the pruning test below reruns the frozen library on the tuning slice and, if it runs, checks that the landed driver gives 85 and 95 again.

## Follow-up registration: learned against authored at a work budget · December 12, 12:25 pm PT

**Question.** Is "the 64 learned words match or beat the 133 authored macros"
real, or an artifact of the 1.5 s budget and machine load? At 1.5 s the
authored arm timed out on 382 of 600 dev tasks and ran under more load, and
the same macros reach 30.8% on the Codex engine.

**Budget in search work.** The engine now stops after a fixed number of
attempts (one word tried at one beam node, applied to the four probe
examples), so a run is deterministic and load cannot change it. A 60 s wall
cap per task stays only as a guard and is reported if it fires. How much work
1.5 s bought, median over timed-out tuning-slice tasks at low load: about
1.3M attempts for 28 ops at width 4,096, 0.4–0.7M for the learned words
(measured under load), 0.23M for the authored macros at width 256. Authored
attempts are dearer because macros such as `gcd` loop.

- **B1 = 250,000 attempts** per task, about what 1.5 s bought the authored arm.
- **B2 = 1,000,000 attempts**, four times B1.

**Arms.** No words; the frozen first 64 words of `arm2-r3-words.json` (no
re-mining); the 133 authored macros. For each arm and budget, choose the width
from {64, 256, 1,024, 4,096} by tuning-slice solve rate (the same 291 tasks),
ties to the smaller; a width whose tuning wall time projects past 1,200 s for
600 dev tasks is ineligible. Determinism check: one tuning cell run twice must
give identical rows. Then one dev read per arm per budget, six in all. Wall
clock reported for every read.

**Prediction.** Per unit of search work the authored macros are worth more:
they bundle loops a learned word lacks, and their 1.5 s handicap was the cost
of running them. I expect authored ≥ learned at B1 (about 28% against 26%)
and authored ahead at B2 (about 32% against 30%), so the 1.5 s result was
mostly execution cost.

**Reading.** "Ahead" means at least 2 points (12 tasks) on dev with a paired
sign test p < 0.05; otherwise "level".

- Authored ahead at B2: per unit of search work the authored library is
  better, and the 1.5 s result reflects the cost of running macros (real per
  second, not per search step). The learned-words claim narrows to "as good at
  equal wall clock on this engine".
- Learned level or ahead at both budgets: the claim holds with the macros'
  execution cost and load removed.
- Authored ahead at B1 only: budget-dependent; report both and claim neither.

### Follow-up settings frozen before the dev reads · December 12, 2:10 pm PT

**Deviation: VM table.** The first tuning sweep showed the authored arm
stopping on the engine's 3M-entry value table, not the budget, on up to 173 of
291 tasks at 1M attempts (its macros build many intermediate values). Before
any dev read I raised the table to 12M entries (`52b8101`; about 0.8 GB per
worker on the worst tasks measured) and reran the authored cells only: no other
cell had hit the table, so their results are unchanged by it. The wall guard
went from 60 s to 120 s per task; no run of either arm has hit it.

Tuning slice (291 tasks), solved, by width; **bold** is the chosen width.
Projected dev wall (tuning wall × 600/291) is in brackets where it matters.
The machine was shared (load 40–70 from other agents' browsers and jobs), so
wall times are inflated; the solve counts are not affected.

| arm | budget | 64 | 256 | 1,024 | 4,096 |
|---|---|---|---|---|---|
| 28 ops | 250k | 26 | 33 | **44** | 31 |
| learned 64 | 250k | 62 | 72 | 81 | **85** |
| authored 133 | 250k | 82 | 88 | **90** (592 s) | 79 (676 s) |
| 28 ops | 1M | 26 | 33 | 46 | **49** |
| learned 64 | 1M | 62 | 72 | 81 | **95** |
| authored 133 | 1M | 82 | 89 (613 s) | **104** (1,084 s) | 99 (1,754 s, out) |

**Determinism.** The authored arm run twice at each budget (250k width 256 on
the 3M table; 1M width 256 on the 12M table) gave identical rows: same program,
termination, attempts and depth for all 291 tasks.

On the tuning slice the authored arm is ahead at both budgets (90 against 85
and 104 against 95), so the registered prediction leans true before dev.

### Follow-up result · December 12, 2:07–2:57 pm PT

Commit `7fed23a`, clean, one read per arm per budget, back to back. Seed 0.
No task errored, hit the 120 s guard or stuck in grading.

| traced dev, solved of 100 per band | 0–1 | 2 | 3 | 4–5 | 6–8 | 9+ | all 600 | width | wall (whole command) |
|---|---|---|---|---|---|---|---|---|---|
| 250k: 28 ops | 54 | 33 | 16 | 8 | 2 | 2 | 19.2% | 1,024 | 59 s |
| 250k: learned 64 | 68 | 52 | 22 | 15 | 7 | 2 | 27.7% | 4,096 | 86 s |
| 250k: authored 133 | 65 | 51 | 39 | 8 | 9 | 2 | 29.0% | 1,024 | 631 s |
| 1M: 28 ops | 56 | 40 | 22 | 10 | 2 | 2 | 22.0% | 4,096 | 229 s |
| 1M: learned 64 | 68 | 55 | 26 | 17 | 9 | 2 | 29.5% | 4,096 | 244 s |
| 1M: authored 133 | 70 | 55 | 44 | 11 | 10 | 2 | 32.0% | 1,024 | **1,739 s** |

Learned against authored, paired on dev: at 250k, 62 tasks only learned
solves and 70 only authored (sign test p = 0.54); at 1M, 60 and 75
(p = 0.23). Both word sets beat 28 ops by a wide margin at both budgets
(learned 58/7 and 55/10, authored 98/39 and 103/43).

- **Reading: level at both budgets by the registered test**, so "the claim
  holds with execution cost and load removed" is the registered verdict. The
  point estimates lean the other way, as predicted: authored leads by 8 tasks
  (1.3 points) and 15 tasks (2.5 points), and it led on the tuning slice at
  both budgets too (90 against 85, 104 against 95). The 1M lead meets the
  2-point size but not p < 0.05.
- **What changes from the 1.5 s run.** "Learned beats authored" does not
  survive equal search work: the 1.5 s gap (175 against 153) came from the
  cost of running macros and from load, and on equal attempts the authored
  macros are level or slightly ahead. The defensible claim is **learned words
  match the authored macros per unit of search work and are about 7 times
  cheaper per task in wall clock** (86 s against 631 s at 250k; 244 s against
  1,739 s at 1M).
- **Where they differ.** Authored macros win at 3 trace steps (39 against 22,
  44 against 26); learned words win at 4–5 steps (15 against 8, 17 against 11).
  More budget helps authored more (+18 tasks from 250k to 1M against +11).
  The training slice does not show this by-length pattern (see the
  December 13 analysis below), so read it as one dev draw, not a finding.
- **Memorising.** Authored fits fail held-out more often: 78 of 252 fits at
  250k and 119 of 311 at 1M, against 35 of 201 and 45 of 222 for learned.

**Determinism.** Two same-setting tuning repeats (authored, 250k width 256 and
1M width 256) matched row for row on all 291 tasks. Dev reads were not
repeated; with an attempts budget a repeat can differ only if the 120 s guard
fires, which never happened.

**Deviations.**
- The VM table went from 3M to 12M entries after the first tuning sweep and
  before any dev read; the authored cells were rerun (registered above). Even
  at 12M, 34 of 600 authored dev searches at 1M stopped on the table, so the
  authored arm is still slightly short of its budget there.
- **The 1M authored read took 1,739 s, over `BEST`'s 1,272 s.** Its projected
  time from the tuning slice was 1,084 s; both were measured with the machine
  at load 40–55 from other agents. I did not rerun it at a narrower width,
  since that would choose on dev. Every other read was under 640 s.
- Registration said 12:40 pm; it was committed at about 12:25 pm and the time
  was corrected in the next commit.

**Limits.** One seed. Attempts count a word tried at a node regardless of how
much work it does; authored attempts cost about 7 times the wall time of
learned ones here, so equal attempts is generous to the authored arm. Widths
were chosen on 291 tasks from four values. The two budgets read the same 600
tasks, so the readings are not independent.

**Evidence.** In the run directory: `b{250000,1000000}-dev-{none,learned,authored}.json`
with `.rows.jsonl`, `.log`, `.time`; tuning cells `b*-tune-*.json` (authored
with the 12M table: `*-a12m.json`), repeats `*-repeat.json`;
`budget-choices.json`; `figure-budget.png` and `figure-budget.json`; launch
scripts `launch/budget-*.sh` and `launch/budget-choose.py`.

## Follow-up analysis: why the two libraries differ · December 13

**What ran.** A read-only analysis of the saved rows on the 291-task tuning
slice, in the frozen cells `b{250000,1000000}-tune-learned-w4096` and
`b{250000,1000000}-tune-authored-w1024-a12m`. No search was run and the dev
rows were not opened, because the purpose is to change the mining rule. An
Opus 5.5 subagent did the analysis; the counts of tasks only one arm solves,
the corpus op counts and the wrong-fit counts below were recounted
independently from the same files and agree.

**They differ by kind of concept, not by task length.** Tasks only one arm
solves, at 1M attempts (250k in brackets):

| Trace steps (tasks) | Learned only | Authored only |
|---|---|---|
| 0–1 (47) | 14 (13) | 8 (6) |
| 2 (84) | 18 (14) | 16 (12) |
| 3 (47) | 6 (7) | 9 (8) |
| 4–5 (78) | 4 (4) | 16 (16) |
| 6–8 (34) | 0 (1) | 2 (2) |
| All (291) | 42 (39) | 51 (44) |

- **Authored only.** 47 of the 51 tasks use a macro that expands to control
  flow (`ifte`, `filter`, `nil`, a comparison or `dip`): sort, reverse,
  min2/max2, range, pack2/3, differences, dedup, max/min. 25 need only one or
  two actions.
- **Learned only.** 30 of the 42 use a word that fuses an operator with a
  constant (multiply by 10, halve, multiply by 3, push 4). The authored arm
  needs two actions for the same step, and ran out of budget on 31 of these
  tasks and stopped on a wrong fit on the other 11.
- **Dev's by-length pattern is not on the slice.** There the authored arm
  leads at 4–5 steps (16 against 4). One task family supplies 5 of the
  learned-only tasks and another 4 of the authored-only ones, so a split by
  length on 47 to 84 tasks is fragile.

**The mining rule could not have found the control-flow words: its corpus has
none.** The round-3 corpus is what the 28-op search solved (641 programs,
5,317 base ops). `ifte` appears in no family, `lt?` and `eq?` in one each,
`filter` in two, `nil` in three, `dip` in ten. Run on the witness corpus,
whose programs were found with the authored macros, the same rule recovers 23
authored macros exactly, including reverse, pack2, max, min, abs and mod; but
58 of its 128 words then cross a bracket (for example `] ifte ] fold`).

**What the 64 learned words are.** 15 are never used in a tuning-slice solve
in any of the eight learned budget cells, and four of those appear only in
wrong fits. About 21 are one pattern with a different constant or quoted
function (add k, multiply by k, map f, fold f). Two compute the identical
function. One 16-op word from two families won because the gain counts word-level
tokens saved (2 families × 5 beats a pair seen in 9 families).

**Wrong fits.** A fit is a program that matches the shown examples. Authored
fits fail held-out in 54 of 144 cases at 250k (38%) and 71 of 175 at 1M (41%);
learned in 25 of 110 (23%) and 37 of 132 (28%). Failing authored fits expand to
a median of 52 and 107 base ops, against 12 and 14 for fits that pass. The
macros behind them map many inputs to one output (isqrt, digit-sum, log2,
abs, last), so they match four shown examples by coincidence. The beam
returns its first fit, so a wrong fit ends that task's search.

**Limits.** The tuning slice chose the library size and the beam width, so
word usage on it is not held out from that choice. No rerun. The held-out
examples behind each wrong fit were not opened, and why dev's by-length
pattern differs from the slice's is unexplained. Whether the beam's
stack-distance ranking favours a fused constant over a pushed one was not
checked.

**Candidate changes, none run.**
1. Choose words by how the search uses them: drop a word with no solves, or
   with more wrong fits than solves, on held-out train tasks. Then choose the
   library size again on the slice and compare with 85 and 95 solves.
2. Mine only bracket-balanced fragments, and give a word a slot for a
   constant or a quoted function. Balanced-only mining needs no engine change;
   slots do.
3. Give the rule a corpus with control flow: search the mining split's
   unsolved families harder with the current library until `ifte` reaches at
   least two families, re-mine, and compare on the slice. This is the largest
   lever, since 47 of the authored arm's 51 extra solves need control flow.
4. Among several fits, prefer the one with the shortest expansion in base
   ops, given how far apart failing and passing fits are in length. This
   needs the beam to return more than its first fit.

## Follow-up registration: dropping words the search does not use · December 13, 9:35 am PT

**Question.** Does the 64-word library carry words the search does not use,
and does dropping them raise the solve rate at equal search work? This is
candidate change 1 above, and what the library-learning literature recommends
after every mining round.

**Why it may have little room.** On the tuning slice 15 of the 64 words appear
in no solve, but the slice has 291 tasks. On the 2,053 tasks the words were
mined from, most of them probably appear in some solve.

**Step 1: measure the room (one run).** The frozen 64 words at width 4,096 and
250k attempts a task on the mining split, the 2,053 train tasks outside the
tuning slice. `prune.py` then drops a word that appears in no graded solve, or
in more wrong fits than solves.

**Step 2, only if step 1 drops at least 10 words.** On the tuning slice at 250k
and 1M attempts, width 4,096: the full 64 words again, and the kept words. The
rerun of the full library should reproduce the frozen cells (85 and 95 solves),
because the driver changed after the review. If it does not, report the
difference and compare the pruned library with the rerun.

**Prediction.** Step 1 drops fewer than 10 words (my guess is about 5) and the
test ends there: choosing the library size by solve rate already kept it lean.
If step 2 runs, +1 to +5 tasks of 291 at each budget.

**Reading.** Written so that whoever reads the output can apply it.
- Step 1 drops fewer than 10 words: "little room". Record the count and the
  dropped words. No step 2.
- Step 2: "helps" if the pruned library is ahead by at least 6 tasks (2 points)
  at both budgets; "hurts" if it is behind by at least 6 at either; otherwise
  "no effect".
- What each would change: "helps" means prune inside every mining round and
  run the rounds again. "Hurts" means use on the mined tasks does not predict
  use on other families, so do not prune by use.

**Limits known now.** One seed. Use is counted on the tasks the words were
mined from. The library size and the width were chosen on the tuning slice,
which favours the unpruned library. Dev is not read.

**Launch.** `launch/prune-when-quiet.sh` in the run directory waits for the
machine's one-minute load to stay under 9 for two minutes, then runs
`launch/prune.sh` under the 12 GB memory cap on 8 cores: about 4 minutes for
step 1 and 6 for step 2. It writes `prune-mine-b250000.json`,
`prune-words.json`, `prune.log` and, if step 2 runs,
`prune-b{250000,1000000}-tune-{full,pruned}.json`. Its process id is in
`prune-when-quiet.pid`. The waiter was started at 10:02 am PT on December 13
from `~/repos/worktrees/wandering-light/learned-words`, a checkout at `766d45a`:
the landed code less the last two review rounds, which changed only how
mining rounds are compared. `prune.py` now takes the solve summary
(`prune-mine-b250000.json`) and counts a word only against rows searched with
the same word body.

## Follow-up registration: choosing the shortest of several fits · December 13, 10:15 am PT

**Question.** The beam returns the first program that fits the shown examples, and that ends the task's search. Many first fits are wrong on held-out examples. On the 291-task tuning slice, 25 of 110 fits are wrong at 250k attempts and 37 of 132 at 1M with the 64 learned words; for the 133 authored macros it is 54 of 144 and 71 of 175. Length separates them: failing authored fits expand to a median of 52 and 107 base ops, passing ones to 12 and 14. If the beam keeps searching after a fit and the shortest of several fits is right more often than the first, that is a cheap gain. Four times the budget buys 10 tasks for learned words (85 to 95) and 14 for authored macros (90 to 104) on this slice.

**Engine change.** After a fit the beam keeps going until it has collected M distinct fits (default 8) or a stop ends the search (attempts budget, VM table, the 120 s guard). Fits are distinct after expanding words to base ops, and are returned in the order found. A fit is not expanded further. With M = 1 the beam stops at the first fit as before. The search up to the first fit is the same for any M, so the first collected fit is the M = 1 program. A unit test pins program, termination, attempts and depth on seven tiny tasks recorded with the engine at `766d45a`; they match. The same seven searches run with the old and new engines gave identical results.

**Arms.** One search per task gives three readings, so the comparison is paired and costs one run:
- **first:** the first fit, today's behaviour;
- **shortest:** the fit with the fewest base ops after expanding words, ties to the first found;
- **oracle:** solved if any collected fit passes held-out. It is not a chooser but the ceiling for any chooser over these fits.

Every collected fit is graded by the unmodified `stack_pbe_eval.grade` (20 s alarm per fit) and stored in the row with its length and grade.

**Cells.** Tuning slice only (291 train tasks), seed 0, M = 8:
- learned 64 words, width 4,096, at 250k and at 1M attempts;
- authored 133 macros, width 1,024, 12M VM table, at 250k and at 1M.

These are the frozen tuning cells. **Built-in check:** `first` must reproduce their solve counts: 85 and 95 (learned), 90 and 104 (authored).

**Work.** Continuing after a fit spends work that the first-fit run did not, within the same attempts cap. Every fitted task now runs to its budget or to 8 fits. So `shortest` and `oracle` use more search per fitted task than `first`, though never more than the cap. The row records attempts spent and why collecting stopped (`fit_stop`).

**Prediction** (solved of 291):

| cell | first | shortest | oracle |
|---|---:|---:|---:|
| learned, 250k | 85 | 89 | 94 |
| learned, 1M | 95 | 100 | 106 |
| authored, 250k | 90 | 98 | 104 |
| authored, 1M | 104 | 113 | 120 |

Reasons:
- Wrong authored fits are long (median 52 and 107 ops) and right ones short. A shorter right fit is often reachable soon after the long first one, so shortest helps authored macros most.
- Learned words expand to shorter programs, so length separates fits less.
- A few tasks lose: the shortest fit is a short program that only memorises the 6 shown examples, where the longer first fit was right. I expect 1 to 3 per cell.
- The oracle stays well under 291, because tasks with no fit gain nothing from collecting more.

**Reading.** Written to be applied to the four `fits-*.json` files. In each, `summary.fits.<chooser>.solved` gives the counts. `summary.fits.shortest_vs_first` and `summary.fits.oracle_vs_shortest` give the paired gains and losses over the fitted tasks where both choosers were graded, and `unpaired`, the fitted tasks where either was not. Every rule below uses paired counts, never a difference of raw totals. A reading is **"inconclusive"** if counting all of its unpaired tasks as gains, or all as losses, could move it across a threshold.
0. If `first` differs from 85 / 95 / 90 / 104 in a cell, report the difference and do not read that cell: it is not the frozen search.
1. Per library, with net = gains − losses of shortest against first in each cell: **"helps"** if net ≥ 6 tasks (2 points) at both budgets; **"hurts"** if net ≤ −3 at either budget; otherwise **"no effect"**.
2. Per library: **"worth a budget step"** if, over the tasks graded for both shortest in the 250k cell and first in the 1M cell (paired by task from the two rows files), shortest at 250k has at least as many gains as losses against first at 1M.
3. Per cell: **"chooser room"** if oracle against shortest has gains − losses ≥ 6.

*Changed after review, December 13, before any measured run:* rules 1–3 first subtracted raw solve totals, which counts a task whose shortest fit timed out in grading as a loss. They now use paired gains and losses with the inconclusive rule above. The same review made the engine record the empty program as the first fit, and grading time out per fit, the first included, so a timeout on the first fit no longer drops the later ones.

**What would change the plan.**
- "Helps": make shortest-of-8 the driver's default and register one dev read per library at 1M with it. "Worth a budget step" also means that, per unit of search, choosing beats searching longer.
- "No effect" with chooser room: length is the wrong signal, but the right program is often among the fits. Try another chooser that uses only shown data, for example agreement between fits on generated inputs.
- "No effect" without chooser room: the fits rarely differ in held-out behaviour, so drop the idea.
- "Hurts": short fits memorise; never prefer length without a check.

**Limits known now.**
- These are the tuning-slice tasks on which the widths and the library size were chosen, so the absolute rates are flattering; the comparison between choosers is paired and unaffected.
- One seed.
- M = 8 is not tuned.
- Fits are distinct as base-op sequences. Two fits can differ in text and agree on every input, so "several fits" overstates behavioural variety.
- A fit whose grading times out is ungraded for any chooser that picks it, and the oracle is then ungraded unless another fit passes.
- Dev is not read.

**Launch.** `launch/shortest-fit.sh <checkout>` in the run directory runs the four cells one after another through `launch/capped-at.sh` (12 GB cap, CPUs 0–7). It writes `fits-b{250000,1000000}-tune-{learned-w4096,authored-w1024}-m8.{json,rows.jsonl,log,time}`. The guard is 120 s per task in all four cells; the frozen learned cells used 60 s, but no task reached it. Estimated wall time: about 30 minutes at a load average near 50, 45 at most. That projects every task running its full budget, from the frozen cells' budget-exhausted search times: about 45 s, 140 s, 450 s and 1,030 s, plus grading the extra fits. Plumbing smoke run (5 tuning tasks, learned words, 1,000 attempts, 8 fits, the code of this commit before committing): `fits-smoke.*`, 7.7 s.

Code: `--fits` in [run.py](../experiments/learned_words/run.py) (`choose_fits`, `summarize_fits`); engine change in [beam.cpp](../experiments/learned_words/beam.cpp) and [beam.py](../experiments/learned_words/beam.py); tests in [test_learned_words.py](../tests/test_learned_words.py).
