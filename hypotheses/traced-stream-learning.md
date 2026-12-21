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
