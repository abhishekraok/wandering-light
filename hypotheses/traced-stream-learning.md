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
