# Can a solver pay for learning as it works?

## Before the first stream, 2026-12-21 Pacific

**Prediction.** On a stream of previously unseen problems,
learning from earlier successes pays for itself within the
stream. Test the total cost of all first encounters, including
the ones that teach the learner. Many cheap searches can be
useful both as answers and as demonstrations. A separate
[pretraining pass](traced-fast-bootstrap.md) lost to spending
its cost directly on search. Here the learner never searches
a problem twice.

Take the score-before-learning idea from the
[prequential proposal](prequential-cost-to-clear.md) and the
reuse of solutions from [OOPS](https://arxiv.org/abs/cs/0207097).
This solver learns action probabilities and possibly new
actions. It makes no optimality claim. Also check whether
the learner even needs a correctness signal.

1. Use only the same pool of traced **training** groups as
   the [held-out checks](traced-counterexample-teacher.md#challenge-vs-ordinary-search-2026-12-21-pacific).
   Remove entire generating programs touching tune. Keep copies
   of a generating program together. Shuffle the groups with
   seed 0. Form consecutive batches by group and solve a whole
   batch before any update. Report the first submitted answer
   only. At that point the experiment can reveal one bit of
   feedback, success on held-out training examples. Keep the
   successful trajectories for the next batch. Never feed the
   solver a hidden pair. In a second version accept every
   submitted fit, without using feedback at all.
2. Start with fixed prices. Fit a cheap log-linear predictor
   on past solutions using the current features and L2 at 16.
   First try a single update after the first 25%, then updates
   after 12.5%, 25% and 50% of groups. Compare the unconditioned
   marginal prices with predicted prices at 60% and full strength.
   Use deterministic full-batch fitting, trying a small fixed
   number of gradient steps for speed. If worthwhile try a
   single library induction at the first or last update with
   the usual limit of 96 and a fresh conditional fit. Always
   expand learned words to primitive programs before grading.
   Use the same earlier groups for matched controls. Check
   how much the supervision comes from incorrect fits.
3. Give each policy 10k proposals per problem with delayed
   evaluation, lifted words, a 10% reservation for joins and no
   list decomposition. Also try 50k and a 20 ms deadline with
   a 50k ceiling. Compare fixed with equal attempts or deadline
   and also more attempts to cover cost (12.5k, 15k, 20k or
   60k, 75k, 100k, more if needed). Charge all process CPU
   and monotonic elapsed time for setup, searching, grading,
   updating and writing answers. Use the same prebuilt engine
   and separate fresh processes including controls. Charge
   inference also within each deadline. Check cheaper simple
   controls and a frozen full student separately. The full
   student must train only on disjoint groups for any control
   on that stream.
4. **Decision.** A gain of at least 2 points over fixed,
   also positive on 4+ steps, at equal or lower CPU and elapsed
   time, or at least 15% less CPU and elapsed time without a
   solve loss. Check seeds 1 and 2 on finalists and require
   positive changes overall and at 4+ on both new orders.
   Inspect first-quarter and last-half scores and paired
   intervals by source group. Intervals conditional on the
   learned policies do not capture order variance. Attribute
   a gain to conditioning, verification or inducing functions
   only for 1 further point or 10% savings vs the ablation.
   If simple rules tie prefer the one requiring less feedback
   and fewer updates. If a rule works also freeze the resulting
   policy and check held-out transfer. No learning on tune or
   dev, no locked test. Evidence including pilot sources and
   digests in `checkpoints/traced-open-20261220/`.

## Check the stream order

A trial with no correctness feedback reached 66.54%, with
47.47% on 4+ steps. Of all fits submitted, 19.46% were
incorrect. The learner used all fits, including the errors.
It updated after 12.5%, 25% and 50% of the groups, inducing
functions only at the last update. No second search. The
update digests agree with the paths submitted strictly before
each batch and the complete group order replays from seed 0.
Every submitted program regrades identically. The smoke run
used restricted cores during a separate grading job, so make
no cost comparison from it. Evidence in
`launch/{stream-sanity.sh,stream.py}`, `strial-blindlib.json`
and `audit-strial.json`. Run the comparison from scratch.

## First encounter at 10k

**Matching operations to the problem matters more than feedback
on these first encounters.** Same order for all runs, seed 0.
Three updates after 12.5%, 25% and 50% of generating groups,
with optional function induction only at the last update.
A single update always happens at 25%. A fit without feedback
uses all submitted programs, including the incorrect ones.
A verified fit learns only from successes. The policy uses
40 accelerated full-batch gradient steps on the same L2-regularized
objective. The preconditioner bounds the covariance of a
categorical draw by half the identity. No intermediate policy
was trained before the stream.

| Solver | Solve | 4+ | Last half | Full CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Fixed 10k | 60.20% | 35.96% | 57.56% | 53.92 | 7.99 |
| Fixed 15k | 62.40% | 38.90% | 60.02% | 67.77 | 9.62 |
| One verified update | 64.83% | 43.68% | 62.87% | 65.23 | 9.87 |
| One verified update with functions | 64.25% | 43.26% | 62.08% | 63.78 | 9.58 |
| Verified marginal frequencies | 60.89% | 38.48% | 59.04% | 63.62 | 9.43 |
| Verified conditional prices | 66.20% | 46.21% | 65.62% | 68.99 | 11.38 |
| Verified at 60% strength | 65.81% | 44.80% | 65.52% | 65.16 | 10.66 |
| No feedback, conditional | 65.95% | 45.37% | 64.83% | 67.72 | 11.42 |
| Verified with functions | 67.02% | 47.89% | 67.29% | 74.62 | 12.43 |
| No feedback with functions | 66.54% | 47.47% | 66.01% | 67.76 | 11.75 |

All fits here are at 10k attempts. The last row reproduces the
smoke run exactly, with the same programs and work. The no-update
control with the same batch boundaries also reproduces fixed.
A single update with a library falls just short of the 2 point
criterion compared with fixed at 15k. The other conditional fits
need larger controls to cover elapsed time. Of all submissions
by the feedback-free price learner, 19.69% were incorrect.
Fitting used only 1.39 CPU s. Process costs include the grader,
launch, updates and recording outputs. The native binary was
already built for both arms. Independent replay matches 100%
of recorded grades and all update digests match the preceding
submissions. See `launch/{first-contact.sh,stream2.py,watch.py}`,
`ste-*.{json,rows.jsonl,monotonic.json}` and `audit-ste.json`.

## Can imitation work without knowing which answers generalized?

An [unverified shallow teacher](traced-fast-bootstrap.md#shallow-training-on-tune)
was weak. The stream trial suggests the answer may change
once the search can compose more useful programs. Treat every
submitted program that fits the shown examples as a positive
demonstration. Compare to requiring full verification on the
same set of first-answer searches. Hold the downstream solver
fixed. This is a test of what feedback the learner needs.
Evaluation always uses the complete grader.

- Learn one set of prices and functions at the end of the
  stream, for future tasks. Use fixed-price 10k and 50k
  harvesting and the comparable single streams with intermediate
  price updates. For the latter use the version that never
  consults the grading signal during learning. Train from
  the same eligible source groups in each contrast. Include
  the single ordinary teacher trained on all mining groups
  as a reference. For fixed-price search try the full set of
  mining groups too. Use no examples from tune for training.
- Compare a fit using all submissions against verified ones
  at matched word mass and with no rescaling. Treat the
  unscaled, all-submission version as the candidate deployable
  without grading. Also compare a random subset of submissions
  matched to the verified training size if the noisier recipe
  wins. Holding both label mass and size fixed needs a
  verification pass, so those are scientific controls only.
- Check 10k, 20 ms with 50k ceiling, and 50k with the standard
  delayed solver, lifts, functions and joins. Recheck clock
  comparisons in both orders if material. Expect accuracy
  within 1 point of verified at 50k or 20 ms with no more than
  10% extra solver CPU and summed wall. Require superiority to
  fixed with cheaper alternatives given more work, positive on
  4+ steps. Check candidates on excluded groups including the
  earlier KodCode transfer before advancing. Do not charge
  offline training as free on the first encounter.
- If verified and unverified versions transfer similarly,
  use the simpler, feedback-free one as a reference and keep
  the full active teacher as a separate method. Profitability
  on the stream remains a separate test. If useful also combine
  the online [work accounts](traced-operator-credit.md) with the
  stream, applying exactly the same rule to fixed and learned
  prices. Keep the earlier cost controls and decision rule.

## How much fixed search pays for the updates?

**Coverage and time tell different stories.** This comparison
adds end-to-end control budgets to the [earlier first-encounter
runs](#first-encounter-at-10k), with the same random order.
For 10k the learner imitating its own submissions and inducing
functions at halfway gets 66.54% vs 64.98% for fixed 25k.
That is +1.56 points [0.10, 3.05], 19.31% less CPU, 1.28%
less elapsed. The single verified update reaches 64.83% vs
63.57% at 20k fixed. Neither reaches the 2 point target. In
particular the control at 30k takes *less* CPU and elapsed
time than 25k in this run. Small cost differences are noisy.

Under a per-call deadline, fixed 20 ms gets 57.62% and
57.23%, vs 61.13% for imitating submissions, 61.86% for
using successes, 57.18% for global frequency. The verified
student inducing functions halfway gets 62.59%, beating fixed
at 40 ms by 0.58 points [−0.90, 2.08]. The single verified
update gets 61.96% vs 60.89% for 30 ms fixed. Late returns
were 1.19% of timed calls. All were counted as misses.

| First encounters | Solve | 4+ | Last half | Full CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|
| Fixed 50k | 67.17% | 46.77% | 64.83% | 108.11 | 14.68 |
| Fixed 60k | 68.00% | 48.03% | 65.72% | 106.76 | 14.45 |
| Verified once at 50k | 70.34% | 52.95% | 68.96% | 106.77 | 14.85 |
| Verified at 50k | 71.55% | 55.34% | 70.73% | 108.71 | 16.72 |
| No feedback at 50k | 71.07% | 54.63% | 70.24% | 104.10 | 16.01 |
| Verified with functions at 50k | 71.94% | 56.74% | 71.51% | 113.43 | 17.84 |
| No feedback with functions at 50k | 71.85% | 55.76% | 71.81% | 106.98 | 16.44 |

At 50k the added value of verification with functions is
+0.10 points [−0.78, 0.97]. Inducing functions without
feedback adds 0.78 points [0.05, 1.53]. Neither earns the
1 point attribution on this order. All programs regrade
identically. Every update digest recomputes from strictly
earlier submissions. Fixed 60k finishes sooner than every
50k learner. Extend to 75k and 100k fixed before drawing
conclusions at equal cost. Repeat on fresh orders under
the original decision rule. See `launch/{cost-resume.sh,imitate-stream.sh,streampairs.py}`,
`stb-*.json`, `stfirst-pairs.json` and `audit-stb.json`.

## Paying for every update, seed 0

**Feedback-free learning clears the cost screen at 50k.**
Spend the time saved by avoiding updates on up to 100k
attempts per problem instead. The system that learns prices
and then functions from its own submissions solves more of
these training problems on their first encounter. All costs
include the initial fixed-price searches, fit, inference,
grading, and process and file overhead. Same prebuilt engine.

| Stream in order of execution | Solve | 4+ | Full CPU s | Elapsed s |
|---|---:|---:|---:|---:|
| Fixed 60k | 68.00% | 48.03% | 102.76 | 13.92 |
| No feedback with functions, 50k | 71.85% | 55.76% | 92.87 | 14.26 |
| Fixed 75k | 68.44% | 48.88% | 112.67 | 15.17 |
| No feedback, one 50k update at 25% | 70.53% | 53.93% | 97.13 | 13.53 |
| Fixed 100k | 69.80% | 51.83% | 129.61 | 17.53 |
| No feedback, prices only, 50k | 71.07% | 54.63% | 90.94 | 14.27 |
| Verified with functions, 50k | 71.94% | 56.74% | 96.66 | 14.52 |
| Fixed 75k again | 68.44% | 48.88% | 114.67 | 15.49 |

Against 75k the change from feedback-free learning with functions
is +3.41 points [1.94, 4.92] and +6.88 on 4+ steps with 17.57%
less CPU and 6.03% less elapsed. Against 100k it is +2.05
[0.58, 3.52] and +3.93 on 4+ steps with 28.34% less CPU
and 18.65% less elapsed. The intervals pair by source, conditional
on this order and the learned policy. The stage at halfway
induces functions once. Other policies also pass against 75k,
even the one-update version. That version gains only 0.73
points against 100k. For this reason keep the price learner
with functions as the primary candidate and check price
learning alone and with verification separately.

Submission agreement with the earlier runs is 100%, including
work and grade. The prices-only duplicate was interrupted
during its first attempt and replaced by a full capped run.
No memory kill reported. All completed arms independently
regrade with 100% agreement. See `launch/{cover-and-generalize.sh,cover-resume.sh}`,
`interrupted-stx-self/`, `stx-*.json`, `stx-pairs.json` and
`audit-stx.json`.

### Confirmation in the solver

Implement the learner and rerun the original order for
equivalence, then orders 1 and 2. Use fresh controls in
alternating order. Derive the scheduling groups from the
original training source file inside the timed process in
both arms, counting the cost. The policies still receive
only the examples shown. Use 50k attempts with no feedback
as primary, vs 75k and 100k fixed, allowing larger fixed
controls if either cost is uncovered. Include 50k fixed and
compare updates with and without functions, with and without
verification. The original requirement for positive changes
overall and on 4+ steps on each order still applies.
Also freeze the policy as of halfway and check its transfer
to unseen groups before any dev evaluation. No learning
on downstream evaluation tasks.

## Transfer of a feedback-free harvest

**A learner can work without grades and use them later.**
Hold the programs found during search fixed, then fit one
policy and library for future tasks. The stream searches use
no correctness feedback. Each starts with fixed prices, learns
prices after 12.5%, 25% and 50% of groups, and leaves the
action set unchanged during mining. A separate fit either
uses all first submissions or learns from the verified ones.
The two streams below refer to their training search caps.
All submitted programs match the shown pairs.

| Search generating the labels | Fit at end | 10k tune | 20 ms tune | 50k tune | 4+ at 50k |
|---|---|---:|---:|---:|---:|
| 10k fixed | All | 64.26% | 63.92% | 69.07% | 55.75% |
| 10k fixed | Verified | 65.98% | 64.26% | 70.79% | 57.52% |
| 10k stream | All | 66.67% | 65.29% | 70.79% | 56.64% |
| 10k stream | Verified | 68.04% | 65.64% | 71.13% | 57.52% |
| 50k fixed | All | 69.42% | 67.35% | 71.48% | 60.18% |
| 50k fixed | Verified | 69.42% | 68.73% | 73.20% | 63.72% |
| 50k stream | All | 69.07% | 66.67% | 72.16% | 61.06% |
| 50k stream | All, matched mass | 69.76% | 67.01% | 72.51% | 61.95% |
| 50k stream | Verified | 70.45% | 68.38% | 74.91% | 66.37% |
| Earlier library | Verified | 70.79% | 67.01% | 72.51% | 63.72% |
| Full active student | Verified | 71.48% | 68.38% | 73.88% | 64.60% |

The feedback-free final fit misses the target at 50k. The
verified fit on the stream harvest gains 1.72 points at 50k
vs the same fit on fixed-price searches, and uses 7.18 vs 7.37
solver CPU s, 7.58 vs 7.81 summed wall. The apparent gains over
the full student are small, and scores at 10k are lower.
Loading all mining groups instead of the stream ordering
reproduces the original single-pass verified parameters exactly.
Each fit uses the same optimizer, regularization and library
limit as before. The all-submission version never needs a
correctness signal, except in the matched-mass scientific control.
Independent regrading agrees on 100% of returns. Timings span
variable machine load. See
`launch/{imitate-first.sh,imitate-stream.sh,nojudge.py,cover-resume.sh}`,
`nbfit-{a,b}.log`, `nb-*.npz`, `nbt-*.json` and
`audit-nbt{10,ms,50}.json`.

### Confirm whether learning during work improves the next policy

Take the same held-out folds, including the KodCode transfer.
For each, use a fresh 50k stream without correctness feedback
and fit a verified model with functions at the end. Compare
against the same final fit on a single 50k fixed pass, the
all-submission fit and the full active teacher. Include the
purely self-taught prices and functions learned halfway through
the stream as a separate control. The submitted programs of the
first half do not depend on later function induction. Reproduce
that update from the recorded prefix and verify equivalence
to an actual integrated run. Compare 10k attempts, 20 ms with
50k ceiling and 50k attempts on future tasks. Use twice the
attempts for cheaper controls if needed. Keep the same positive
overall and long-task criterion as for the smaller teacher.
The primary contrast for the value of the stream is at 50k
against the verified one-pass model. The primary contrast
for a learner with no grade signal is against fixed search.
Keep the full active teacher if it performs materially better.
Do not transfer across evaluation tasks or use their feedback.

## Learning on first encounters across shuffles

![First encounters and total computation](../reports/traced-open-search-20261220/stream.png)

**Imitating submissions pays for itself on the stream.** Same
groups in all orders, with no updates between members of a
group. The solver starts with fixed prices. Updates at 12.5%,
25% and 50% use only paths submitted on earlier batches.
Function induction happens only at 50%. These are first answers
on training problems outside tune. The solver receives no grade
to learn from unless marked verified. The grader runs on all
methods and its cost counts. Means over seeds 0, 1 and 2.

| Policy | Solve | 4+ steps | First quarter | Last half | CPU s | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| Fixed 50k | 67.17% | 46.77% | 68.40% | 66.42% | 102.34 | 25.38 |
| Fixed 75k | 68.44% | 48.88% | 69.18% | 67.69% | 123.82 | 27.86 |
| Fixed 100k | 69.80% | 51.83% | 70.60% | 69.03% | 142.97 | 30.79 |
| Prices 50k | 70.68% | 53.56% | 69.89% | 70.83% | 107.07 | 27.12 |
| Prices and functions 50k | 71.65% | 54.73% | 69.89% | 72.79% | 109.28 | 27.56 |
| Verified prices and functions 50k | 71.99% | 55.81% | 69.70% | 73.18% | 113.52 | 27.84 |

The closest fixed control covering CPU and elapsed on every
order is 75k. The change from learning prices and functions is
+3.21 points [1.97, 4.49] overall and +5.85 [3.44, 8.36]
at 4+, using 11.74% less CPU and 1.09% less elapsed. The
elapsed difference is small. Against the more generous 100k
control the changes are +1.85 [0.60, 3.12] and +2.90
[0.55, 5.31], with 23.56% less CPU and 10.48% less elapsed.
The overall gains vs 100k by order are +2.05, +1.66 and
+1.85, with positive 4+ gains every time. The first order
alone saves 24.64% CPU. The 2 point target holds against
75k. The mean against 100k misses that target. With the
same 50k cap for fixed search, learning costs 6.79% extra
CPU and 8.58% extra elapsed.

Operation prices alone account for most of the gain.
Functions add 0.97 points [0.50, 1.48], just below the
predeclared 1 point requirement for attribution. Giving
correctness feedback adds 0.34 [−0.18, 0.87] overall,
+1.08 [0.09, 2.10] at 4+. Without feedback 20.57% of
submitted programs fail grading. For the first quarter this
learner trails fixed 100k, then beats it by 3.76 points
[2.02, 5.53] in the last half. The paired 95% bootstrap
keeps all appearances of the same generating solution together
across shuffles. It conditions on the actual policies. It
does not simulate learning again on a resampled stream.

All policies ran in fresh processes with the same native
build available. Computing the source groups took 12.82 s
on average for the learner, included in the 27.56 s.
The full source graph changes 0.00% of assignments here
and no tuning groups overlap. The solver now includes
connections through omitted sources when assigning groups.
The first order reproduces the pilot programs, attempts,
grades, learned functions and parameters exactly. Every
regrade agrees. Every update digest matches the prefix,
including incorrect submissions for feedback-free learning.
Replaying the halfway update from the price-only stream
reproduces the integrated model exactly. The standard
verified fit on the complete price-only stream also
reproduces the pilot weights.

[Implementation](../experiments/traced_fragments/stream.py) ·
[Commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs).
See `launch/{stream-confirmation.sh,watch.py,readstream.py,plot-stream.py,half.py,groupcheck.py,grouplabels.py}`,
`pl*-*.{json,monotonic.json,rows.jsonl}`, `pl-pairs.json`,
`audit-pl{0,1,2}.json`, `source-{check,label-check}.json`
and `gk-full-{half,grade}.npz` in the experiment folder.

## Does a frozen learner transfer?

**Yes for learning without grades. No evidence that learning
during collection improves the final verified model.**
Each model sees only its own training fold. The table pools
the complementary groups. The right column is the separate
check on other families after training only on KodCode.

| Training source and fit | 20 ms | 10k | 50k | 4+ at 50k | Transfer at 50k |
|---|---:|---:|---:|---:|---:|
| No learning | 58.55% | 60.20% | 67.17% | 46.77% | 79.72% |
| Stream, halfway, all submissions | 66.49% | 67.61% | 71.60% | 54.78% | 84.79% |
| Stream, final, all submissions | 69.22% | 70.48% | 73.70% | 57.87% | 85.07% |
| Stream, final, verified | 69.12% | 71.16% | 74.14% | 58.01% | 85.35% |
| Fixed search, final, verified | 69.46% | 70.77% | 74.14% | 58.29% | 85.63% |
| Full counterexample student | 70.29% | 71.94% | 75.69% | 60.96% | 86.76% |

For the predeclared 50k comparisons, learning during mining
changes final verified performance by 0.00 points [−0.97, 0.95]
vs fixed mining. This also loses 0.28 points at 4+.
Filtering the stream at the end changes 73.70% to 74.14%
(+0.44 [−0.39, 1.27]). The apparent tuning advantage did
not replicate. Retain the full teacher for verified training.

Freezing after half the stream gives +4.43 points [2.79, 6.09]
vs fixed at 50k, with 9.51% less solver CPU and 4.80% less
summed solver wall. At 20 ms it gains 7.94 [6.20, 9.68] and
uses 23.45% less CPU. These are search times on held-out
tasks. When training on KodCode only the halfway learner gains
5.07 [2.25, 8.05] at 50k, using 4.29% more CPU there and
18.13% less at 20 ms, where it gains 7.32 [3.70, 11.14].
The final model without grades gains 6.53 [4.85, 8.22] at
50k on the pooled groups and 5.35 [2.69, 8.21] on the other
families. That model uses all submissions from the price-only
stream for a final library and the offline optimizer.

The replay check agrees on every returned answer. The
mining folds cover exactly the intended groups. Late answers
get no credit. Clock costs vary with host load, particularly
on the second fold. See `launch/{stream-transfer.sh,nojudge.py,half.py,pairfold.py,othergroups.py}`,
`gk*.{json,npz}`, `nb*-online-blind.npz`, `audit-gk*.json`,
`gk-grouped.json` and `gk-second.json`.

## Frozen test of reuse on dev, before running

Take the integrated learner that never used a training grade.
Freeze the checkpoint that served the second half of each
50k training stream. **Primary.** Compare the mean solve rate
at 50k to fixed 50k and then to fixed 75k and 100k with the
same engine. Use the original seed 0 and report sensitivity
across all stream shuffles. Expect +3 points vs fixed 50k
and a positive 4+ and beyond-replay change. For a compute
claim require a positive gain with no more summed solver
wall or CPU, extending fixed to 125k or 150k if needed.
Use paired intervals by source, with repeats kept together.
At 20 ms with 50k ceiling, interleave fresh fixed and frozen
checkpoints in alternating orders. Seed 0 is primary at the
deadline. Check transfer after training only on KodCode.
Check the seed 0 price-only checkpoint and the final fit
to all submissions from that stream at 50k and 20 ms.
Keep the [full counterexample student](traced-counterexample-teacher.md)
as reference. For the beyond-replay diagnostic, test every
program actually submitted before each checkpoint update,
including incorrect fits. The final fit uses the complete
price-only stream. Keep its replay pool separate.

All development-set scores come from frozen models. Separate
the cost of using an existing checkpoint from paying for
training. Also consider a sequence where the stream and the
later problems are both real work. Charge every process in
that case and report each stage separately, comparing to fixed
controls that also did the earlier work. As a stricter cold
case charge the entire stream against dev without crediting
the earlier answers. Make no claim about the locked test.

## Can the final fit be reproduced with all grades removed?

The [new fit option](../experiments/traced_fragments/policy.py)
keeps the first submitted program per training problem,
allowing the empty program as a valid submission. It ignores
all grades including in the optional extension. The standard
fit still requires verification.

Repeat the price-only stream on a scratch training payload
with held-out pairs, reference solutions and descriptions
removed, same task identifiers and shown examples. Strip
all grades and keep just the returned path, program and ID
in a separate log. Fit the final library and prices with
`--feedback submitted`. Require exactly the same programs,
actions, attempt counts, functions and fitted parameters as
the full run. The grade fields in this diagnostic have no
meaning for solving the original problems. Use only original
payload regrades for scoring. Inspect the full cost of the
final fit on an unmodified stream too.

Repeat the final fit for the other predeclared shuffles to
check if the first order is exceptional. No changes to the
learner based on dev, no training on evaluation tasks. Run
the same 20 ms and 50k contrasts, fixed and verified controls
in alternating order, reporting means and variation across
shuffles. Check 4+ and replay again for the new archives.
This is a robustness check on the secondary result. The
halfway comparison remains primary.

## Reusing a frozen learner on traced dev

**The learning transfers.** At 20 ms the seed 0 model frozen
at halfway moves 50.17% to 58.28%, +8.11 points [5.37, 11.04].
The other orderings reach 56.61% and 56.33%. Every
model is trained on a shuffled stream of training groups with
tuning excluded and sees only its own earlier submissions.
The [dev figure](../reports/traced-open-search-20261220/dev.png)
also includes a model trained with [corrections](traced-counterexample-teacher.md#correcting-a-training-fit-helps-at-20-ms-on-dev).

| Frozen policy, 20 ms | Solve | 4+ steps | Beyond replay, fixed → learned | Solver CPU vs fixed |
|---|---:|---:|---:|---:|
| Fixed | 50.17% | 22.00% | — | — |
| Halfway, seed 0 | 58.28% | 31.67% | 42.86% → 50.44% | −12.34% |
| Halfway, seed 1 | 56.61% | 29.11% | 42.23% → 47.16% | −11.85% |
| Halfway, seed 2 | 56.33% | 30.56% | 42.63% → 47.68% | −12.46% |
| Final fit, seed 0 | **59.28%** | **34.00%** | **37.43% → 46.17%** | −18.17% |

The halfway models learned prices and added functions during
the stream. The final fit uses **all** first answers from a
stream learning prices alone, then induces functions and
refits prices once. This secondary policy gains +9.11 points
[6.48, 11.92] at the deadline and +12.00 [7.82, 16.89] at
4+ reference steps. Summed solver wall falls 18.88% and VM
executions fall 30.04%. The entire dev job including startup
and grading uses 14.36% more CPU and 14.07% more elapsed.
The saving applies to solving with a loaded policy.

The replay test includes even incorrect submissions from
the model's own archive. The seed 0 full archive covers
26.83%, the halfway pools cover 17.17% to 18.83%, and no
classifications are unresolved. A dev task stays in the
beyond-replay subset only if no complete submission solves
it. On this subset the full fit gains +8.73 [5.51, 12.22].
This still permits using familiar pieces in new combinations.

### The 50k attempt test and paying for earlier work

The primary halfway model averages **62.56%** at 50k across
orders (64.17%, 62.00%, 61.50%). This clears the +3 point
target vs fixed 50k by a narrow margin. It also costs more.
The difference vs the next larger control is inconclusive.

| Fixed cap | Solve | Halfway change in points, 95% interval | Solver CPU change | Summed wall change |
|---|---:|---:|---:|---:|
| 50k | 59.50% | +3.06 [0.59, 5.57] | +14.34% | +14.37% |
| 75k | 61.67% | +0.89 [−1.60, 3.33] | −19.27% | −19.01% |
| 100k | 61.83% | +0.72 [−1.72, 3.13] | −38.85% | −38.93% |

At 4+ steps the change vs fixed 50k is 34.67% → 37.00%.
The beyond-replay gain ranges from +1.41 to +4.83 points
at this cap. The seed 0 halfway price-only model reaches
62.17%, the final fit reaches 64.00%, and the verified
counterexample student reaches 65.00%. The final fit uses
4.31% more solver CPU than fixed 50k. Against fixed 75k
it uses 26.35% less, gaining +2.33 [−0.34, 4.99].
All intervals resample source groups, keeping all runs
together. All grades were independently reproduced. No
late answers count. No use of the locked test.

If the stream also needs answers, charge the full jobs for
both stages. With learning at 50k, first encounters on the
stream reach 71.65% and dev reaches 62.56%. The respective
job costs average 109.28 and 45.78 CPU seconds, 27.56 and
6.66 elapsed. Together they cost 155.06 CPU and 34.22
elapsed. Fixed 75k reaches 68.44% then 61.67% at 175.62 CPU
and 35.23 elapsed. Fixed 100k reaches 69.80% then 61.83%
at 209.95 CPU and 40.21 elapsed. The small elapsed margin
against 75k is sensitive to host load. If the stream is
pure training overhead, even fixed 100k on dev alone costs
only 66.98 CPU and 9.42 elapsed. No cold-start win. The
seed 0 final fit costs 6.48 CPU and 6.87 elapsed on top of
the 117.13 CPU and 29.40 elapsed price-only stream.

### Removing the grades

Re-running the seed 0 price-only stream without descriptions,
reference solutions or hidden examples produced identical
programs, actions, stages, proposals and VM executions.
The learner and the final fit from a log stripped down to
identifier, program and path reproduce the original word
order, functions, prior and fitted arrays exactly. Source
identifiers still group related questions before scheduling.
Ignore the scores on the stripped payload. The dev results
above use the real grader throughout.

See [commands](../docs/GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs)
and `checkpoints/traced-open-20261220/` in the main checkout,
especially `launch/{frozen-stream-dev.sh,remove-grades.sh,proof.py,archive.py,aggregate.py,finish-archive.sh}`,
`proof-compare.log`, `redacted-final.npz`, `sf0.npz`,
`pl*-*.monotonic.json`, `sd-*.json`, `audit-sd.json`,
`audit-sd-{full,half0,half1,half2}.json` and
`archive-union.log`. The interrupted comparisons were
finished from the complete archive results.

## The cost of not seeing grades

**The 20 ms result survives different training orders.**
Fit each complete ungraded price-only stream once with
functions. The mean 59.37% vs 50.28% fixed is +9.09
percentage points [6.65, 11.70]. At 4+ steps the result
is 34.07% vs 21.78%, +12.30 [8.33, 16.96]. Solver CPU
falls 18.39%, summed wall falls 18.53% and VM executions
fall 27.73%. With startup and grading, total CPU increases
13.02% and elapsed increases 13.00%.

| Frozen policy | 20 ms | 50k |
|---|---:|---:|
| Fixed | 50.28% | 59.50% |
| Final, seed 0 | 59.72% | 64.00% |
| Final, seed 1 | 59.06% | 62.33% |
| Final, seed 2 | 59.33% | 61.83% |
| Counterexample student | 60.17% | 65.00% |

The mean gap to the student is −0.80 [−2.48, 0.87] at
20 ms. At 50k the ungraded models average 62.72%, gaining
+3.22 [0.71, 5.74] over fixed at 5.00% higher solver CPU.
The gap to the student widens to −2.28 [−3.93, −0.70].
This compares complete recipes. The student also benefits
from extra search and its different library.

[Training on KodCode alone](traced-counterexample-teacher.md#does-learning-transfer-to-other-problem-sources)
and checking only other traced families, the seed 0 final fit
gains +5.96 points [3.21, 9.06] vs fixed at 20 ms with
11.97% less solver CPU and 12.81% less summed wall.
The 50k change is +1.90 [−1.61, 5.23] at higher cost.
Halfway gains +4.97 [2.06, 8.24] at 20 ms. The separate
world-v3 dev check with the mixed halfway model is inconclusive.

All independent grades match. The seed 0 final fit at 50k
replicates every program and attempt count. Uncertainty
intervals resample source groups, conditioning on the observed
orders. See `launch/final-shuffles.sh`, `sf-mean.json`,
`sf-*.json`, `sf{0,1,2}.npz`, `audit-sf.json` and the
cross-source records linked above.

### Transfer beyond each order's archive

Independent replay of each complete price-only stream,
including wrong submissions, gives 26.83%, 26.50% and
26.67% coverage of traced dev. No uncertain cases. At
20 ms on the rest, seed 0 gives 37.66% → 46.77%,
seed 1 gives 37.94% → 45.65% and seed 2 gives
37.20% → 46.52%. Changes of +9.11 [5.85, 12.66],
+7.71 [4.73, 10.88] and +9.32 [6.28, 12.69] points.
At 50k the changes are +4.56 [1.09, 8.21], +2.04
[−1.20, 5.32] and +2.05 [−1.45, 5.52]. Replaying
the seed 0 archive here uses the original complete check.
See `launch/{archive-shuffles.sh,sf_archive.py}`,
`audit-sf-{1,2}.json` and `sf-order{0,1,2}.json`.

## Can the solver learn what to skip from ungraded work?

The first [cost estimates](traced-expression-grammar.md)
come from extra search with a teacher. Could a process
learn the same lesson while answering a stream without
any grades? Protecting even incorrect submissions makes
the filter conservative. Estimating the cost of unsuccessful
actions takes no further search. This tests whether it adds
anything beyond imitating the successful paths.

**Prediction.** Protect the pairs present in first submissions
and filter the costliest remaining ones as in the training
profile experiment. Expect at least 15% less solver CPU
and summed wall while losing at most half a point at 50k.
Prefer no loss. Check if additional attempts within the
old solver cost buy an increase. A hard veto may remove
unseen solutions, especially when the source changes.

1. Implement the same work table in the solver with no
   additional pruning rules. Verify that enabling profiling
   by itself preserves every program and attempt count,
   and that the new implementation agrees with the pilot.
   Recreate the original verified profile and check it.
   Identify the final mask with the training profile and
   all programs actually used for the fit.
2. Collect work on the same ungraded price-only stream.
   For the final fit, protect pairs in the compressed
   answers. Transfer the measured base costs by word name.
   New functions have no history and stay available.
   Use the same coverage selected for the verified student.
   Also try the measurements without protection on tune.
   For a simpler fixed vocabulary, try both the regular
   refit and the [ridge update](traced-stream-statistics.md).
   Count the total extra cost of collecting the profiles.
3. Check 20 ms and 50k, then 60k, 65k, 70k and 75k
   reinvestment as appropriate. Carry successes through the
   same excluded groups and KodCode transfer as the ungraded
   learner. No model selection using dev. A later dev test
   needs its own registration. Also consider applying this
   table at the price updates within the stream, with all
   the same cost controls and no reuse of later outcomes.
   Recheck full grades, never train on evaluation tasks and
   keep raw evidence in the same folder.

## Can a learner spend less on the next question without looking at grades?

**Prediction.** When a batch finishes, use the costs of
attempted operations and its own answers to decide which
combinations to skip in the next batch. Past answers
also teach the existing prices and, optionally, functions.
Both positive and negative evidence come from the same
computation. A wrong answer can mistakenly protect an edge,
but so can the right answer to an unrepresentative problem.
The benefit must pay for the bookkeeping.

Apply only the [frozen 35% rule](traced-expression-grammar.md#a-lighter-filter-on-held-out-groups).
Use the accumulated work of previous phases and protect
all their submissions, compressed on a vocabulary change.
Do not reuse a mask or profile from another stream. Include
the standard refit, with and without function discovery,
and a price-only fixed-memory control if it is competitive
in the frozen cost experiment. Also test estimates using
only the most recent phase of work. This lets the learner
revisit previously suppressed choices, at the risk of
repeating work. Always protect all earlier submissions.
No grade features and no recovery attempts.

Use the same shuffled order and nominal cap of 50k.
Compare a fresh unfiltered run, one with the counters but
no filtering and one with filtering. Charge all work from
process launch through the final grade. Predict at least
10% lower total CPU and no elapsed regression for a loss
at most half a point. For an accuracy claim require a
positive paired interval with a positive 4+ change within
both clocks. If near the cost target repeat the strongest
simple variants on the other shuffles and spend part of
the savings at 55k or 60k, including a price-only control.
If a profile drops more than half a point on the first
order, keep the unfiltered comparison. Test on the stream
only, no dev, no locked test. Recheck all grades and
verify that the decisions precede the tasks they affect.

## Filtering from the ungraded stream on tune

Recording work during the original ungraded price-only
stream preserves every program and attempt count. The final
unfiltered weights and induced functions reproduce exactly.
The profile and the ungraded final fit with filtering take
98.58 + 4.89 CPU s and 27.80 + 5.22 elapsed s. The profiler
uses static chunks for aggregation. Compare with matched
unfiltered controls before interpreting the overhead.

| Final fit | 20 ms | 50k | 4+ at 50k | Solver CPU s | Summed wall s |
|---|---:|---:|---:|---:|---:|
| With functions | 68.04% | 72.16% | 61.06% | 7.24 | 7.61 |
| Same, work filter | 69.07% | 71.82% | 61.06% | 6.49 | 6.88 |
| Same, no protection | 68.38% | 72.51% | 61.95% | 6.65 | 7.02 |
| Price-only refit | 67.70% | 71.82% | 61.06% | 7.69 | 8.14 |
| Same, work filter | 69.07% | 72.51% | 61.95% | 6.12 | 6.43 |
| Ridge | 66.32% | 71.13% | 59.29% | 9.30 | 9.83 |
| Same, work filter | 68.04% | 71.48% | 59.29% | 7.19 | 7.57 |

The dictionary change blunts the savings. With functions,
50k saves 10.36% CPU. With the original vocabulary the rule
removes 27.77% of measured edge work and saves 20.42% CPU
on the price-only refit, 22.71% on ridge. At 70k the refit
reaches 73.20% using 7.20 CPU and 7.59 wall seconds, ridge
72.85% with 9.25 CPU and 9.77 wall. The function learner
needs 75k just to recover 72.16%, at higher cost. Some
initial 50k cells overlapped tests on separate cores.
Check timing on held-out groups before drawing conclusions.

Use the two fixed-vocabulary variants in the next test,
including 60k, 65k and 70k vs unfiltered at 50k.
Regenerate each training profile from scratch. Check group
disjointness and reproduce the original stream in that fold
before transferring the filter. Keep the 20 ms comparison.
The ridge model here fits moments on a stream generated by
the regular price learner. This isolates the final update.
All regrades agree. See `launch/{validate-work-and-memory.sh,nwverify.py,statform.py}`,
`nw-stream.json`, `nw-{ungraded,self,refit,ridge,raw}.npz`,
`nx-*.json`, `audit-nw-stream.json` and `audit-nx.json`.

## Filtering transfers across training groups

**The ungraded profiles save time in the fixed vocabulary.**
Regenerating the stream independently in each fold reproduces
100% of programs, attempts, executions and joins. No training
groups intersect the scored groups. The masks exclude 28.42%
to 29.34% of recorded work after protecting all submitted
answers. No grades used in either fit.

| Prices and attempts | Solve | 4+ | Solver CPU s | Summed wall s |
|---|---:|---:|---:|---:|
| Refit 50k | 72.63% | 56.32% | 52.04 | 54.75 |
| Filter 50k | 72.63% | 56.46% | 43.60 | 45.96 |
| Filter 60k | 73.02% | 56.60% | 49.72 | 52.25 |
| Filter 65k | 73.06% | 56.74% | 52.52 | 55.19 |
| Filter 70k | 73.26% | 57.02% | 54.52 | 57.35 |
| Ridge 50k | 73.06% | 56.32% | 61.85 | 65.07 |
| Filter 50k | 72.92% | 56.32% | 49.36 | 52.00 |
| Filter 60k | 73.16% | 56.60% | 56.55 | 59.45 |
| Filter 65k | 73.26% | 56.74% | 58.86 | 61.89 |
| Filter 70k | 73.31% | 56.74% | 62.10 | 65.32 |

At 50k the refit saves 16.23% CPU and 16.06% wall, with
a change of +0.00 points [−0.34, 0.33]. Ridge saves 20.19%
and 20.08%, with −0.15 [−0.55, 0.24]. Reinvestment at
60k for refit and 65k for ridge gains +0.39 [−0.05, 0.83]
and +0.19 [−0.25, 0.64]. Execution counts go up by 12.01%
and 16.59% respectively. A shorter 20 ms deadline gives
68.68% → 69.26% [+0.05, +1.13 points] and
67.90% → 68.73% [+0.24, +1.43 points]. Single timing order,
intervals over generating programs only. Both cost criteria
pass on point estimates.

Training on KodCode and scoring other sources at 50k gives
83.66% with and without the filter for the refit and 83.94%
for both ridge fits. CPU savings are 19.28% and 22.93%.
Both are 50.00% on the sparse 4+ slice. At 20 ms the
respective changes are 80.85% → 81.13% and 80.00% → 80.85%.
These are frozen solver costs. The stream experiment below
charges all bookkeeping and learning. A brief encoder check
on separate cores overlapped part of the run. All independent
grades agree, no late credit. See
`launch/{skip-ungraded-holdouts.sh,nk.py,pairfold.py}`,
`nk*-*.json`, `nk-grouped.json` and `audit-nk*.json`.

### Freeze the cost filter for dev

Freeze the price-only refit and the ridge fit on the complete
ungraded stream in order 0, each with and without the same
work filter. The table was learned from that same stream.
Include fixed prices. Primary at 50k, repeat for timing
variation. Require 15% less solver CPU and summed wall with
a drop no larger than half a point. Use medians for costs.
For a secondary solve claim require a positive paired 95%
interval and positive 4+ change at covered cost. Try 60k
and 65k with the mask for reinvestment and a 20 ms deadline
at 50k in rotated orders. Exclude any training answer that
can solve the dev task for the beyond-replay check. Use
the same decomposition-free solver and independent checks.
No new settings or tuning on evaluation tasks.

### Fixed vocabulary on dev

**At 50k, the price-only refit saves 23.79% solver CPU
and 23.83% summed wall time at unchanged accuracy.** This
holds for the model fit to its own ungraded submissions.
The filter suppresses expensive action pairs that never
occurred in those answers. It saved 18.59% CPU and 17.30%
elapsed on the whole evaluation job. These timings start
with a frozen predictor and exclude learning.

| Dev, attempt cap | Unfiltered | Filtered | Filtered 4+ | Filter CPU change | Filter wall change |
|---|---:|---:|---:|---:|---:|
| Refit 50k | 62.33% | 62.33% | 36.33% | −23.79% | −23.83% |
| Reinvest at 60k | 62.33% | 63.00% | 37.33% | −11.98% | −11.74% |
| Reinvest at 65k | 62.33% | 63.33% | 37.67% | −7.02% | −7.04% |
| Ridge 50k | 62.83% | 62.17% | 36.33% | −24.43% | −24.46% |
| Reinvest at 60k | 62.83% | 62.33% | 36.33% | −13.85% | −13.66% |
| Reinvest at 65k | 62.83% | 62.33% | 36.33% | −6.67% | −6.74% |

The control stays at 50k. Medians of rotated timings for
50k, single comparisons for the extra work. Refit passes
the cost screen on point estimates. Its paired change
at 50k is +0.00 points [−0.67, 0.67], leaving some risk
of regression. At 65k it gains +1.00 [0.00, 2.10], falling
short of the positive interval criterion. Beyond whole
training submissions it moves 49.89% → 51.25%. For ridge
the 50k loss of 0.67 points [0.16, 1.40] misses the
tolerance. With the 20 ms deadline the refit moves
58.89% → 58.61% and ridge 56.89% → 57.06%, both uncertain.
All grades matched replay, late runs got no credit. See
`launch/ungraded-cost-dev.sh`, `nm-*.monotonic.json`,
`nm-summary.json` and `audit-nm.json`.

### Filtering before the next batch

**A CPU saving can disappear on the elapsed clock.**
The pilot started with a fresh profile each time and zero
suppression. It fit at the same 12.5%, 25% and 50% boundaries
as the unfiltered models. The first mask dropped 32.77%
of past work after protecting the submitted solutions.
Before using any new mask, only earlier work and earlier
submissions were available. The full history mask kept
more of the savings than using only the most recent batch.

| First order at 50k | No filter | All work | CPU change | Elapsed change | Recent only | CPU change | Elapsed change |
|---|---:|---:|---:|---:|---:|---:|---:|
| Price refit | 71.07% | 70.77% | −11.28% | +1.55% | 70.92% | −7.73% | +2.57% |
| Learn functions | 71.85% | 71.46% | −7.36% | +1.76% | 71.70% | −6.52% | +2.85% |
| Ridge | 71.07% | 70.68% | −13.82% | +1.59% | 70.82% | −8.93% | +2.99% |

Recording alone changes elapsed by +5.51% to +8.08%.
This includes using batched dispatch to collect counters.
All comparisons to plain search charge the counters and
dispatch. With recording alone, every program, join and
attempt count and grade matches the plain run. Updating
a filter in the refit and ridge learners with all past
work comes closest to the target. Repeat both as planned
and include the 55k reinvestment.

The first masked run stopped when the pilot refit wrapper
lacked a new feature argument. Partial files remain in
`interrupted-sx0-ptotal/`. The corrected wrapper accepts
the current interface and asserts that the optional
feature is off. The complete rerun and all other cells
passed independent replay. The history digests match
the sequence of submitted answers and every shared
prefix yields the same mask and work digests. See
`launch/{causal-skip.sh,finish-causal-skip.sh,sxpilot.py,sxpilotB.py,readstream.py}`,
`sx0-pairs.json`, `audit-sx0.json` and
`sx0-*-work.npz`.

### Including the cost of learning what to skip

![Solver and job costs with and without a filter](../reports/traced-open-search-20261220/filtering.png)

**Use the frozen refit for the observed latency saving.**
The online rule uses less CPU even after collecting the
work profiles. It misses the required elapsed time criterion
when the learner pays for everything in the same job.
A change as small as +0.63% in elapsed may be noise. There
is no evidence of a corresponding latency reduction.

| Stream variant | Solve | 4+ | Change in points [95%] | Solver CPU | Total CPU | Total elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Refit, 50k | 70.68% | 53.56% | — | — | — | — |
| Filter, 50k | 70.63% | 53.70% | −0.05 [−0.38, 0.27] | −16.52% | −11.59% | +0.63% |
| Filter, 55k | 70.66% | 54.12% | −0.02 [−0.38, 0.34] | −9.51% | −6.59% | +4.71% |
| Ridge, 50k | 71.26% | 53.89% | — | — | — | — |
| Filter, 50k | 70.84% | 53.60% | −0.42 [−0.76, −0.11] | −17.35% | −12.60% | +2.24% |
| Filter, 55k | 71.07% | 54.03% | −0.19 [−0.57, 0.16] | −11.28% | −7.96% | +6.62% |

The original shuffle and the additional orders use matched
streams within each pair. The intervals cluster on source.
The larger cap returns the ridge estimate closer to the
baseline, with uncertain accuracy changes and higher
elapsed time on both learners. Keep the ordinary stream
as the default. Every grade, work digest and training
prefix checked. See `launch/{confirm-causal-skip.sh,sxpilotB.py,streamreport.py,plot-filtering.py}`,
`sy-orders.json`, `sy*-pairs.json`, `sy*-*-work.npz` and
`audit-sy*.json` in the same directory.

## Does the learner transfer when the work changes?

**Test remembering against starting fresh, in both directions.**
A [bounded learner](streaming-function-discovery.md) working
on a shuffled stream sees a roughly stable mix of problems
as it learns. If the distribution changes, the same memory
can either help it get started or keep it searching in the
wrong places. The earlier [order tests](traced-self-paced-search.md)
changed the difficulty of the first requests. Here both
learners receive exactly the same requests in the same
order. Only one keeps what it has learned.

* Form disjoint blocks using **training** sources outside
  tune. A group goes to the list block if any shown goal
  in the group includes a list. This includes groups with
  different shapes on different examples. The rest form
  the other block. This grouping uses no hidden answers,
  grade, operation or length label. Keep the usual shuffle
  within each block. Also compare to a random partition
  with matched shares of groups. Test both orders.
* Use only the anonymous relation learner with equal
  starting prices, its 16× table and the same 50k per
  request. Charge both blocks in one job. The scheduler
  restarts the doubling intervals at the known boundary
  in both arms. One learner refreshes at the boundary
  and retains all statistics. The other starts the next
  block under the original equal prices with an empty
  memory. The first block must have identical programs,
  attempts and grades. Update only after submissions,
  including wrong ones. Verify the entire chronology
  and independently grade all returns.
* Primary comparison on the second block, aggregating both
  directions so each source is tested once per shuffle.
  Also check the first batch of that block and the direction
  of the effect separately. Measure CPU and elapsed over
  both complete jobs, and CPU in the second block's solver
  calls. Predict at least one point of transfer on random
  partitions, with less transfer across output shapes.
  Repeat seeds if the first changes accuracy by at least
  one point in either direction or 10% in CPU. Require a
  positive paired 95% interval over sources, a positive
  4+ effect and both whole-job costs covered to claim
  efficient transfer. If one direction loses a point,
  check resetting just the candidate dictionary and
  keeping base prices to test what causes the loss.
  No model selection on dev or use of the locked test.

### Can the requests alone say when to forget?

The pilot finds a benefit from keeping memory on random
partitions (69.65% → 73.36%) and a loss on entering the list
block (68.32% → 66.23%). That triggers both repeats and the
prices-only diagnostic. It also motivates an exploratory
check of a decision rule. No tuning of the rule after this
registration.

Use the [difference of feature means](https://jmlr.org/papers/v13/gretton12a.html)
with a linear kernel. Form a relation vector per source by
averaging its shown-request vectors. Compare all old sources
to just the first incoming batch at the known boundary.
Reset when the squared distance exceeds four times the
sum of the two estimated sampling variances of those means
(trace of the unbiased covariance divided by the group
count within each block). Four is a heuristic. No shape
partition indicator, grades or submitted programs as inputs.

Replay the chosen full job since both choices have identical
first blocks. Add the measured cost of computing features
and making the decision from scratch to each chosen job.
Compare to always resetting and always keeping memory on
an equal mixture of the random and shifted streams. Pair
on source across orders and partitions. Expect retention
on random blocks, reset on shape changes and positive
point estimates against both fixed strategies. Require
positive paired intervals, positive 4+ and both costs
covered to go further than this directional check.
Even then, both regimes informed the design. This cannot
establish performance on new shifts or locate a boundary.

### Does new work lie outside the range of earlier experience?

The bidirectional comparison now shows why a symmetric
change detector may be insufficient. Carrying all statistics
helps going from list to other goals by 1.51 points and
hurts in reverse by 1.84. This is a retrospective diagnostic
of that asymmetry. The two direction results motivated it.

Keep only a minimum and maximum per coordinate of the
relation vector over **requests** in the first block.
Reset if a strict majority of the next batch's requests
have any coordinate beyond the old range, allowing 1e−9
for floating-point error. Compare on the same paired
streams and with the same accounting as the mean test.
No separate choice of coordinates, refitting, grades,
partition indicators or threshold search. Predict a reset
on entering the list block and retention otherwise.
A failure in either direction, or no increase over always
remembering on the mixture, would weaken this account.

Shape is visible in the representation, so this tests
whether a cheap generic statistic can express the
asymmetry on these particular blocks. It cannot test
generalization to different distribution shifts.

## Transfer depends on direction

**The stable mix rewards memory. Changing the shape of
the goal can reverse its effect.** The first-block programs,
attempts, calls, actions and grades were identical within
each comparison. All solutions were regraded, and the
expanded submissions available at each update reconstruct
the training history. This is first-encounter accuracy on
training streams outside tune. The costs include both
blocks. Differences use paired 95% intervals over sources,
including all orders and both directions together for
pooled rows.

| Second block | Reset | Retain | Change in points | 4+ change | First batch change | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random partition | 69.30% | 73.49% | +4.19 [3.30, 5.09] | +5.43 | +11.55 | −7.47% | −4.15% |
| Goal shift pooled | 70.63% | 70.66% | +0.03 [−0.90, 0.97] | +0.66 | +2.09 | +0.90% | +0.13% |
| List to other | 72.22% | 73.73% | +1.51 [0.27, 2.78] | +4.35 | +7.55 | +6.19% | +1.80% |
| Other to list | 68.62% | 66.78% | −1.84 [−3.24, −0.44] | −2.67 | −3.21 | −4.41% | −1.58% |

Second-block solver CPU falls 25.46% on random partitions.
After a goal shift it increases 16.07% going from list
goals to others and falls 12.33% in reverse. The aggregate
change of +0.29% hides both.

**Dropping just the candidate table leaves much of the
effect.** Keeping base-action statistics and allowing new
functions to form again gives 73.38% from list to other
(+1.16 [0.06, 2.30]) and 67.11% in reverse (−1.51
[−2.71, −0.33]). The pooled score is 70.61%, saving 4.90%
CPU and 5.33% elapsed vs resetting. Interference can
persist through the base prices and the searches they
induce.

**A change in means detects both shifts, but costs a
useful transfer.** On the equal mixture, always resetting
gets 69.96%, always keeping 72.07%, and resetting after
a large change in mean 72.06%. The difference from always
keeping is −0.02 points [−0.48, 0.45].

**Checking feature ranges picks the useful direction here.**
Between 76.7% and 87.5% of incoming requests exceed prior
ranges entering the list block, compared with 0% in reverse
and at most 1.6% on random splits. On the mixture, this
decision gets 72.48%, up 2.52 points [1.91, 3.13] with 2.04%
less CPU and 0.89% less elapsed than always resetting.
Against always remembering it adds 0.41 [0.10, 0.71] but
uses 1.30% more CPU and 1.12% more elapsed. Both decisions
replay whole matched jobs and add time to compute features
and decide. The intervals condition on those decisions.
They omit uncertainty across new workloads. These regimes
motivated both rules.

Raw evidence under `checkpoints/traced-open-20261220/` includes
`launch/{retaining-prior-experience.sh,confirm-retention.sh,finish-retention.sh,shift.py,shiftcheck.py,shiftgate.py,shiftbox.py}`,
`sw{0,12,012-prior}-proof.json`, `audit-sw{0,12,012-prior}.json`,
`shiftgate.json` and `shiftbox.json`. A launcher exited with
SIGTERM during a repeat. The unfinished logs are in
`interrupted-sw1-mix-b-keep/`. Only the completed capped
rerun enters the analysis.

### A different change in requests

Freeze the range decision. Replace the list split with
**input arity**. The first group now has at least one
shown request with multiple inputs, the second has no
such request. Run both orders with the same paired
seeds, memory, scheduling, attempts, verification and
costs. No mixing with random partitions. Compare
always resetting, always keeping and the range rule.
I expect the rule to keep experience moving from many
inputs to one, reset in reverse and improve accuracy
over always keeping. A nonpositive point estimate rejects
that prediction. To recommend the rule, require a
positive paired interval, a positive 4+ effect and
both costs covered vs both constant choices. This is a
new partition of the same training tasks. No further
adjustments to the rule.

## Coverage is a poor guide to transfer

![Effects of retaining memory](../reports/traced-open-search-20261220/retention.png)

**Reject the proposed reset rule.** On the input partition,
100% of incoming requests in the first batch fall outside
some prior feature range in both directions and all orders.
Retaining memory improves accuracy from 70.37% to 71.94%,
+1.57 points [0.67, 2.47]. It saves 5.55% CPU, 3.23% elapsed
and 15.56% second-block solver CPU. The 4+ gain is +2.11
[0.37, 3.90] and the first-batch gain is +7.96 [4.41, 11.68].

| Second block | Reset | Keep | Change in points | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|
| Single input | 70.22% | 72.66% | +2.44 [1.02, 3.91] | −7.64% | −4.43% |
| Multiple inputs | 70.46% | 71.53% | +1.08 [−0.08, 2.21] | −3.46% | −2.02% |

As in the earlier test, the membership criterion is applied to
each source as a whole. The learner can transfer useful action
preferences across a complete shift on a feature. Using
the range rule gives 70.37%, with 6.04% more CPU and 4.09%
more elapsed than always retaining memory. The rule stays
out of the solver. A stronger test would use the return on
old knowledge during actual search, charging for collecting
any such signal. A decision based on shown fits would also
need checking against the risk of shortcuts.

The first blocks again agree exactly and independent grading
reproduces all returns. See `launch/{input-shift.sh,arity.py,aritycheck.py,aritybox.py,plot-retention.py}`,
`ar-{proof,box}.json` and `audit-ar.json` in the same directory.

## Prior experience with the weight of a batch

Instead of predicting when a shift will hurt, reduce
how long the old data can dominate. At the known boundary,
clear the function candidates as in the base-price control.
Scale all old base-action counts, feature cross products
and the Gram matrix by the first scheduled batch size in
source groups divided by the old prefix size (capped at
one). This is roughly a batch of prior evidence. Actions
per group can differ. Continue accumulating at full weight
including the first incoming batch. Keep the scheduler,
ungraded feedback and all other settings.

Predict this will reduce the loss entering the list
block relative to carrying base prices undiluted. Require
a positive paired interval on that direction against the
base-price control, and a positive gain with a positive
interval, positive 4+ effect and both costs covered vs
resetting and full retention on the equal mixture of
random, goal and arity partitions to prefer the change.
Report each regime as well. Pair whole sources across
orders, directions and regimes. Compare with the
existing matched jobs, checking agreement on the first
block and regrading all new answers. No sweep. Since
the earlier outcomes motivated this experiment, treat
it as exploratory even if it passes.

## Discounting old evidence helps one direction and hurts overall

**Keep full retention as the default.** Giving old evidence
the weight of a batch helps precisely where the price learner
had interfered. When entering the list block, discounting
raises 67.11% to 69.24% relative to keeping full base statistics
with an empty function table. This is +2.13 points [1.08,
3.23] with 2.02% less CPU and 2.03% less elapsed. Relative
to keeping everything, it gains 2.47 points [1.17, 3.76].
Relative to a fresh start the difference is inconclusive
at +0.63 [−0.11, 1.39].

![Comparison of prior weights](../reports/traced-open-search-20261220/prior-weight.png)

| Workload | Reset | Full retention | Discount | Change vs full in points | CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Random partition | 69.30% | 73.49% | 70.94% | −2.55 [−3.29, −1.83] | +3.43% | −0.16% |
| Goal change | 70.63% | 70.66% | 71.36% | +0.70 [−0.11, 1.50] | −6.08% | −6.36% |
| Input count change | 70.37% | 71.94% | 71.26% | −0.68 [−1.51, 0.18] | +3.48% | +1.67% |
| Equal mixture | 70.10% | 72.03% | 71.19% | −0.84 [−1.37, −0.32] | +0.09% | −1.74% |

On the mixture the discounted learner beats a fresh start by
1.09 points [0.73, 1.46] and saves 3.94% CPU and 4.09% elapsed.
Against retaining everything it loses 1.17 points on 4+
[−2.23, −0.14]. It also clears the function table, so only
the comparison with full base statistics and an empty table
isolates discounting. No universal discount or reset rule
earns a place here. A learner should prefer evidence about
the usefulness of prior knowledge over the novelty of the
requests alone. How to obtain that evidence cheaply remains
open.

First blocks agree, update histories reconstruct, independent
grading reproduces every result, and attempts stay within the
cap. Jobs used the same prebuilt engine in separate processes.
The historic controls ran at different times, so small timing
margins are weak evidence. See `launch/{discount-history.sh,discount.py,dscheck.py,plot-prior-weight.py}`,
`ds-proof.json` and `audit-ds.json` beside the other experiments.

## Can the old model predict the first answers to new questions?

**Before the diagnostic, 2026-12-21 Pacific.** A learner that
[discounts all old evidence](#discounting-old-evidence-helps-one-direction-and-hurts-overall)
fixes one shift but gives up more than it recovers. A gate based
on unfamiliar inputs failed. Test an alternative based on whether
the old evidence predicts the **operations a search actually
uses** in the new regime, approximated by search submissions.

Use the earlier paired streams in
`checkpoints/traced-open-20261220/`. No new search in this
diagnostic. Compare a full prefix with a prefix weighted as one
batch. Both predict the base actions in each new submitted path
before incorporating that path. Expand temporary function IDs
with the correct batch dictionary, exclude unpriced reads and
skip requests with no returned program. Use no correctness,
task-origin or reference data. The controller knows where each
block starts, as before.

* For the simplest score use action frequency with add-one
  smoothing, measuring the log predictive probability by
  updating the counts after each source. For the second use
  the same relation-based ridge estimates as the solver,
  frozen over each incoming batch. Training on a solution is
  allowed only after scoring it. Compare cumulative prediction
  loss, as in [online prediction with changing experts](https://papers.nips.cc/paper/2440-online-learning-of-non-stationary-sequences.pdf).
  Count each priced occurrence once. Do not adapt word
  identities or features during scoring.
* Measure how often the discounted model leads after the
  first batch, and before later batches weighted by each upcoming
  batch's share of requests. Resolve ties in favor of retention.
  Compare actual paths submitted with memory, with a reset
  (less selection bias toward the old prices), and with a
  discount to test dependence on the solver. Old and fresh
  predictions within each comparison see the same answers.
* I expect the new evidence to favor discounting on entry
  to list goals and full retention on random splits. The
  crucial control is the arity change that fooled the range
  rule. Require the preferred decision for more than half
  the remaining requests in each of those conditions, both
  on retained and on reset paths, before trying that score
  as an adaptive discount in live search. Check the reverse
  direction separately. These are in-sample diagnostics
  of previously observed effects. No claim of a solve gain
  from prediction scores.

Put new scripts, timings and data digests in
`checkpoints/learning-value-20261221/`. Keep the locked test
untouched.

## Predictive value depends on who collected the evidence

**Conditional prediction passes the diagnostic.** The simpler
frequency comparison would discount in both directions of
the goal change and, on paths collected from scratch,
on 76.34% of incoming work after a change in input count.
It fails the latter control. Keep the existing conditional
estimator. This measure of compatibility need not imply
that executing under those prices will be useful.

| Incoming work | Frequency on retained paths | Conditional on retained paths | Conditional on reset paths | Conditional on discounted paths |
|---|---:|---:|---:|---:|
| Random | 0.00% | 0.00% | 0.00% | 0.00% |
| List to other | 100.00% | 0.00% | 37.47% | 3.93% |
| Other to list | 100.00% | 100.00% | 100.00% | 100.00% |
| Input count changes | 1.85% | 0.00% | 22.78% | 5.02% |

Entries are the share of requests after the first batch
for which a model with discounted history has lower
cumulative log loss so far. Source orders are paired.
On retained paths the decision after just the first batch
matches every later conditional decision. On reset paths
moving from multiple to single inputs would discount
63.77% of subsequent requests, a weakness even though
the pooled input-change condition passes. Sampling the
answers under a model can favor that model. The conditional
test on reset paths gives an imperfect check.
All expanded history digests reproduced. See
`launch/{predict.py,transfer-diagnostic.sh}`,
`predict.json` and `predict.log` under
`checkpoints/learning-value-20261221/`.

### Decide once from the first batch

**Before running.** Use the first incoming batch with
the old memory, including the learned functions. In
parallel with the usual update maintain a temporary
alternative as in the previous discount experiment,
with an empty candidate table and a batch of effective
old data. Score all first-batch submissions, expressed
in base actions, with both models fixed at the boundary.
Use the lower cumulative conditional log loss, breaking
ties toward retention. Discard the other set of statistics
after this batch. No rescoring earlier tasks, no access
to partition identity or past grades in the learner.

Re-run both the unmodified retained control and the
adaptive learner, alternating order. Check timings and
identical answers on unchanged paths against the previous
records. Keep the known boundary, source order, 50k cap
and all other settings. Measure the second block including
the first batch, charging both blocks from launch through
grading. Pair by source across orders and regimes. Check
decisions independently against the first batch of the
control, training histories and grades against replay.
Compare to a fresh start and unconditional discount using
the existing runs.

I expect a gain on entry to the list block with no change
on random or arity splits. Require +1 percentage point there,
a positive paired interval and positive 4+ on the equal
mixture vs retaining everything for an accuracy result.
For an efficiency result also require both clocks covered
or show the comparison against the stronger control given
5% extra attempts per incoming request. Use the latter
comparison only if necessary. Report first-block timing
variation where measurable. A new split would be needed
to test the decision rule beyond the regimes that motivated it.

## First-batch prediction helps on a particular transition

![Choosing which old experience to discount](../reports/learning-value-20261221/live.png)

**At equal attempts the rule helped on entry to list outputs.**
The predictor discounts old evidence on every such transition
and keeps it on every other one. Entering the list block, the
solve rate improves from 66.78% to 68.32%, +1.55 points [0.52,
2.57]. On 4+ reference steps it improves from 49.24% to 52.00%.
Starting with a discount immediately would have reached 69.24%
on this transition. Having to form an opinion from the first
batch costs 0.92 points here. With a fresh start the rate would
have been 68.62%.

On the mixture, 72.03% to 72.26%, +0.23 [0.08, 0.38] vs
retaining, and 55.06% to 55.54% on 4+. This is also above
applying a discount everywhere (71.19%) and starting over
(70.10%). Intervals resample source programs, preserving
different appearances across orders and shifts. Both controls
use their earlier records. The rule was developed on these
shifts. The results measure the live decision and its cost.

Calculating the decision takes 0.049 CPU s per stream on
average. First-block solver CPU varied by +0.37%. Job CPU
including both blocks rose 0.77%, elapsed 0.40% vs the new
retention run. For entry to lists alone CPU rose 2.26% and
elapsed 0.55%. Use the registered 5% extra incoming work
comparison before claiming a compute gain.

Every decision matched the independent log ratios. The original
retention paths and all eligible update histories reproduced,
and independent replay agreed on 100% of returns. See
`launch/{live-prediction.sh,choose.py,verify-live.sh,livecheck.py,plot-live.py}`,
`lv*.rows.jsonl`, `lv-proof.json` and `audit-lv.json` under
`checkpoints/learning-value-20261221/`.

### A shift defined by source, before a new run

Can the same log-loss decision survive a change unrelated to the
partition that motivated it? Take the training source groups from
the same streams and divide them by whether any member comes
from KodCode. Run both directions, orders 0, 1 and 2, without
refitting the decision rule. No source labels or task lengths
enter the model. Keep the original 50k cap for both treatments
and include the retained control at 52.5k on incoming work if
either clock is higher. Charge both blocks as before. Check
the log ratios by recomputing the frozen predictors from the
retained paths. Stop with this external check unless it points
to a transferable improvement.

I expect to retain history on most of this workload despite
the change. Require less than a half-point loss on incoming
work and on longer tasks vs keeping the model. A tie from
choosing retention throughout demonstrates stability only.
For positive evidence require a positive paired interval vs
retention on this new split including longer tasks, with
CPU and elapsed covered. Regardless of the outcome, the
known boundary and common action language limit this test.

## Paying for a live choice

![Comparison with longer retained search](../reports/learning-value-20261221/live-extra.png)

Giving retention 5% extra attempts on incoming work raises
its solve rate to 72.15%. The adaptive rule scores 72.26%,
+0.10 points [−0.06, 0.27]. The 4+ difference is +0.28
[−0.02, 0.59]. The adaptive run uses 2.69% less CPU and
2.91% less elapsed, including both blocks. **No clear
aggregate win over spending more on search.**

Entering list outputs, the adaptive rule does pass the
registered comparison. The change is 66.81% to 68.32%,
+1.51 points [0.49, 2.54] with 0.97% less CPU and 2.24%
less elapsed. At 4+ the change is 49.60% to 52.00%, +2.40
[0.90, 3.96]. On the random split and changes in input count,
where it always chooses retention, extra search predictably
helps the control by 0.13 and 0.16 points respectively.

Independent replay agrees on 100% of returns. The launches
for the reverse input-count change on orders 0 and 1 ended
with a termination signal before any result. No memory kill
appears in the unit log. Retained those logs, reran both
with the same cap and excluded the interrupted runs. The
5% increase is recorded as `incoming_cap` on the new controls.
See `launch/live-cover{,-rest,-next}.sh`, `lvx*-extra.json`,
`audit-lvx.json`, `lvx-proof.json` and `launch/plot-live-extra.py`.

## No change on a transition between sources

Keep the history in every order, in **both** directions.
For KodCode to other groups the first batch favors keeping
it by 104.93 to 124.98 nats. For the reverse change it
favors keeping it by 13.63 to 26.33 nats. Reconstructing
the predictors independently gives the same decisions.
Every program, charge in calls and grade is the same
as retaining all previous work, 84.79% when moving out of
KodCode and 67.94% when moving into it. Pooled incoming
solve rate is 70.86% and 4+ solve rate is 50.98%. This
confirms stability only. Independent regrading agrees
throughout. Averaging over orders, the decision cost
0.055 CPU seconds. The full jobs use 1.15% less CPU but
0.24% more elapsed. Include the planned longer control
before closing this question. See
`launch/{source.py,source-shift.sh,sourcepred.py,sourcecheck.py}`,
`sf*-source-*.json`, `sourcepred.log`, `audit-sf.json` and
`sf-proof.json` in the same main-checkout directory.

### Cost coverage on the source change

With 5% more search on incoming requests, retaining history
scores 71.02% overall and 51.40% at 4+. The adaptive rule
still scores 70.86% and 50.98%, with 6.88% less job CPU
and 17.44% less elapsed. Paired differences are −0.16
points [−0.34, 0.02] overall, −0.42 [−0.77, −0.09] at
4+. There is no gain from this choice on these transitions.
Keep simple retention as the default. The source change
never actually induces a decision to forget. It therefore
gives no evidence about how well the discount would work
after a genuine change in the usefulness of past actions.

Independent replay agrees on 100%. An interruption during
audit left no result or memory-kill report. Preserved the
incomplete logs and reran the audit under the same cap.
See `launch/{source-cover,audit-again}.sh`, `interrupted-audit-sfx/`,
`sfx*-extra.json`, `audit-sfx.json` and `sfx-proof.json`.
