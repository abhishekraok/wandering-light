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
