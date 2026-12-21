# Can search learn when more computation is worth paying for?

## Before measuring, 2026-12-21 Pacific

**Prediction.** A problem that rarely yields a new answer
after the first short search should often stop there. This is
a different target from judging the difficulty of the whole
problem. Easy problems often finish by themselves, so successful
early searches can be uninformative about a decision to continue.
Compare a predicted *return on further search* to a simple
limit and to predicting only cost or success.

[Per-instance solver selection](https://arxiv.org/abs/1111.2249)
predicts performance on a new problem. [Adaptive allocation of
test-time compute](https://arxiv.org/abs/2506.12721) exploits
differences in problem difficulty. Here there is one search
engine and one frozen [counterexample student](traced-counterexample-teacher.md).
The additional decision is when to stop. It uses information
already available to the price predictor. There is no access
to hidden inputs or answers during inference and no updates
between evaluation tasks.

1. Start from the first submissions in the existing 50k
   fixed-price pass, then the price-only [stream](traced-stream-learning.md).
   Compare with logs from the same kind of learned policy if
   needed. Learn a small regularized linear predictor from
   training problems that still consume work near a short
   cap. Predict whether the rest of the search produces a
   submission, or a verified answer if allowed to see training
   grades. Also predict remaining CPU cost. Use the same
   normalized features of the shown examples, ridge or logistic
   regression with regularization 16. Screen prediction of
   late answers per unit cost, answers alone, cost alone,
   all-task success and a random ordering. A simple baseline
   uses only the size of the problem. Fit and calibrate on
   the mining groups. The cases used to fit these models must
   be disjoint from those they evaluate, including all prior
   learning in each fold.
2. Pick a short or long cap from that score. Try 10k vs
   50k attempts first. Score against the exact two recorded
   tuning runs, including the different final joins. Estimate
   cost from those runs for screening only. Place thresholds
   at training quantiles in 10% steps. Check a lower cap of
   2k or 5k and a higher cap of 75k or 100k as appropriate.
   For timing try 5 ms vs 20 ms with a 50k ceiling. Prefer
   the simplest rule within half a point at comparable cost.
   A policy without a correctness signal for this decision
   is particularly interesting.
3. Confirm finalists by actually running the mixed policy on
   tune, including feature and decision time. Compare uniform
   search from 10k to 50k (intermediate 15k, 20k, 25k, 30k,
   40k as needed to bracket), short deadlines and 20 ms,
   with fresh controls repeated in both orders. The main
   objective is to save 20% of solver CPU **and** summed wall
   without a loss at the same maximum per-task budget. A
   success gain requires at least 1.5 points overall on
   tune, positive at 4+ steps, at or below both costs of the
   uniform control. Separately, allow the learner to reinvest
   savings in selected tasks with a larger maximum. Require
   both cost criteria for this comparison too. Label it as an
   aggregate budget comparison. The individual cap is different.
4. Confirm strong candidates on the same excluded groups and
   the same KodCode transfer as the full teacher. Require
   positive 4+ and overall gains for a solve claim and report
   paired intervals by source. If total savings come with a
   loss of solutions report that tradeoff. A cost-only rule
   winning over prediction of late answers would weaken the
   case for learning more than a cost model. Recheck all saved
   answers. No training on tune, no tuning on dev, no locked
   test. Keep raw logs and pilots under the same
   `checkpoints/traced-open-20261220/` directory.

## When to stop on tune

**The first decision rule does not clearly beat a simpler
choice.** Each gate compares a prediction from shown examples
to the corresponding quantile in earlier training searches
that reached 90% of the short cap. A high score buys the full
search. On tune, among candidate splits between 10k and 50k
attempts, predicting success on all tasks using the held-out
training logs preserves 73.88% and 64.60% at 4+ steps. It
uses 8.70 vs 10.76 solver CPU seconds and 10.65 vs 13.32
summed wall. This falls just short of the CPU requirement.
Predicting late submission per cost gets the same rate at
9.23 CPU seconds, predicted cost alone at 8.97 and size
alone at 9.62. A random score gives 73.54%. The actual
mixed runs reproduce all the paths from the appropriate
short or long uniform runs. A concurrent replay affected
the clock. Independent grading found no disagreement.

For the additional screens use the two real search logs at
the chosen caps. A submission predictor trained without grades
on the price-only stream looks promising when cutting the
lowest training decile to 2k attempts and keeping 50k for the
rest. The simulation retains 73.88% with 26.0% lower cost on
the less favorable clock. At a 100k ceiling simple size or
cost matches the 75.26% control even where the submission
predictor only gets 74.57%. These are selected estimates on
tune. Confirm 2k vs 50k, the larger caps, and 5 vs 20 ms
with actual gated solves. Price the decision inside search.
Include an ordinary grade-free classifier for whether a late
answer exists, a random choice, predicted cost alone and size.
A rule that needs supervised results from other folds cannot
be used inside one of those folds without fresh training.

Evidence `launch/{effort.py,effort-pilot.sh,learning-controls.sh,learning-resume.sh,stat-fit.sh}`,
`efi-*.json`, `audit-efi.json`, `eff-sim-*.json` and
`sim*-*.json` in the experiment folder.
