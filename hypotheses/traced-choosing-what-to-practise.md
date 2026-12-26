# Which training problems are worth another try?

## Before splitting discovery from repair, 2026-12-25 Pacific

**A solver signals its own readiness when it can produce
a plausible but wrong answer.** The cost of correcting
that answer buys both a solution and a test that separates
two programs. Long searches with no plausible solution can
still teach rare skills. A system that always stops at
the first sign of difficulty may never acquire them.
Can we tell when extra effort is likely to teach something
reusable?

[Teacher-student curriculum learning](https://arxiv.org/abs/1707.00183)
tracks changes in performance to allocate practice.
[Enhanced POET](https://proceedings.mlr.press/v119/wang20l.html)
uses transfer among learners and environments. The
[earlier ordering experiment](traced-self-paced-search.md)
chose when to attempt a problem. The [stopping policy](traced-compute-allocation.md)
tried to predict when to stop at deployment. Here the
question is **how to spend a training budget when the
learner can see its own mistakes**. A useful outcome is
a faster learner with the same deployment solver.

* Start with [forward training with corrections](traced-learning-from-corrections.md)
  and no new search. Forward enumeration is independent
  of the limit until the search stops. Replay the decision
  to continue at 2k, 5k, 10k and 20k attempts, inside the
  existing 50k limit. Separate a first submission by the
  cutoff from a first one after it. For a fixed price
  model and vocabulary, the final training label can
  be kept if the whole teaching sequence ended before
  the cutoff. Compare allocating the remaining trials
  only to guesses seen by the cutoff, only to questions
  with no such guess or to every question. Measure
  recovered correct labels per extra attempt and the
  share of long programs retained. A late proposal
  that exhausts a shortened budget can be graded even
  if there is no time to challenge it. Only the final
  verified program qualifies. Check native prefix
  agreement in a live run before relying on this.
* For a change keeping at least 95% of verified labels
  or 90% of the long ones at 20% fewer attempts, implement
  the rule inside the learner. Count all training and
  deployment work. Include uniform caps matched to
  total attempts or the next higher cost, and the full
  learner. Compare against the opposite choice at the
  same initial limit. Match the available feedback and
  keep the original 50k limit per request. Use order
  zero for screening, then the original remaining
  orders for a candidate that comes within a point at
  both 10k and 50k on tune with 10% savings in either
  clock, or gains one point at a cap, improves 4+ there
  and loses at most half a point on the other cap.
* If mistakes alone are a poor signal, try predicting
  the value of a later answer from earlier batches.
  Candidate targets are recovery, action information
  or evidence that a reusable function exists outside
  the original source. Compare predicting each against
  a fixed rule and shuffled rewards. Use no grade of
  the **current** request before attempting it.
* For an improvement require at least 10% less total
  CPU and elapsed without lost solves, or a paired
  increase in solves at 95% over source groups with
  positive change on 4+ after covering both costs.
  Check on the excluded training folds with freshly
  learned functions. Give cheaper comparisons 25%,
  50%, 100% more deployment attempts, doubling further
  to cover both clocks. A diagnostic using fixed
  histories cannot establish the effect on subsequent
  learning. Use no tune, dev or locked test for fitting.

Pilot and evidence under `checkpoints/learning-value-20261221/`
in the main checkout.
