# Should a learner reconsider its old solutions after adding functions?

## Before comparing encodings, 2026-12-21 Pacific

[Learning functions](traced-open-search.md) changes the
language used to solve the next problem. It also changes
how to represent old solutions. Currently we compress the
first verified trees by number of nodes. Later verified
solutions from the [counterexample teacher](traced-counterexample-teacher.md)
use whichever calls the search found. Relearning the whole
vocabulary on those later solutions hurt on tune.

Keep the functions. Learn from several possible ways of
expressing each solution. This applies the idea of
[training over alternative segmentations](https://aclanthology.org/P18-1007/)
to programs with shared arguments. As in [DreamCoder](https://arxiv.org/abs/2006.08381)
a solver can also find alternate implementations that the
new learner considers easier. The question is whether this
feedback helps subsequent requests under the same budget.

* Use the existing active student and verified training
  archive. Reproduce the fit with its original labels.
  As a diagnostic on the archived held-out 50k training
  groups, 16.46% returned an incorrect fit and 7.84%
  found no program. Merely finding more fits has limited
  potential. Report both kinds of error.
* Expand learned calls to their original trees. At each
  node allow a primitive and every supported function
  application that expands to the same subtree, including
  calls that use an argument repeatedly. Charge that
  argument once when using the function. Compute expected
  occurrence counts exactly by dynamic programming.
  Compare full expansion, shortest encoding, uniform,
  and probability proportional to exp(−cost / temperature)
  using current search costs including reads. Try 2 and
  8, plus minimum cost. Verify that expansion is exact.
  These are training targets. Returning an actual program
  still requires normal execution and grading with fuel.
* Separately use verified solutions on the same questions
  from a 10k search with the new functions (`hv-base`).
  Exclude newly solved questions in this comparison. Compare
  replacing, averaging, preferring the cheaper solution and
  averaging across both solutions and their representations.
  Charge the search in full. Add a control that revisits
  only the first path at the same weight. Match supervised
  word mass, regularization, batch, optimizer and schedule.
  Preserve one equally weighted task row before accounting
  for word length. No change at inference.
* Expect competition between names for the same computation
  to be costly. Predict that keeping some supervision on
  primitives and reusing the new library together beats
  either extreme. Compare on tune at 10k and 50k with the
  same lifts, 10% joins, delayed evaluation and cached calls.
  Advance for a point gained at either cap with positive 4+
  change and no more than half a point lost at the other cap,
  or at least 15% lower CPU and elapsed at no solve loss.
  Prefer a single pass if within half a point. For a lead
  give the cheaper control 25%, 50% or 100% extra search
  as needed to cover both clocks, and rotate close timings.
  Require positive paired intervals across held-out source
  groups before dev. Each fit and revisit stays strictly
  within training. No locked test or world evaluation.
  Count training separately and with the first deployment.

Evidence under `checkpoints/learning-value-20261221/` in the
main checkout. The initial diagnosis uses `so?b50-hand.rows.jsonl`
with the [earlier independent audits](traced-synthesizing-inverses.md).

## Alternative labels are ready for a matched fit

The corrected student re-solved 91.36% of archived training solutions
when given 10k attempts. Measured over the archive, 6.53% had a
different expanded tree and 5.62% a cheaper encoding under the student.
Duplicating the original labels leaves the normalized targets identical.
All variants preserve total label weight. Expanding into primitive calls
changes 40.12% of the target mass, while selecting a shortest tree
changes 1.73%. These are training diagnostics. The price refits and
solve comparison remain open.

See `launch/recode-rd-prepare.sh`, `launch/recode.py`, `rd.npz` and
`rd-prepare.log` under the checkpoint folder above. The unrun draft
`launch/planned-recode-rda.sh` starts with the saved labels.

## Changing labels does not pay, 2026-12-25 Pacific

The original-label refit and its duplication control reproduced
71.48% at 10k and 73.88% at 50k on tune. Expanding the learned
functions into primitives fell to 68.38% and 72.51%. Minimizing
tree length gave 71.48% and 73.54%. Selecting the cheaper of
the old and revisited paths produced the strongest 50k result,
74.23% with 65.49% on 4+, compared to 64.60% on 4+ for the
original. At 10k this choice fell to 70.79%. Averaging over
both paths and their available encodings reached 70.79% and
73.88% at best. No variant passed either gate even before
paying for the second search. Keep the original labels.

See `launch/planned-recode-rda.sh`, `rd-train.log`,
`rd-*.npz`, `rda{10,50}-proof.json` and
`audit-rda{10,50}.json`.

## Before giving credit to the decisions search still makes

**What should a learner see after it invents a
shortcut?** If it chose to double a minimum, it
decided to take a minimum once. Expanding the
doubling function into addition counts the minimum
twice and also counts an addition. The expansion
helps discover patterns across generations of
functions. Is it also the right target when learning
which primitive operations to try next?

Separate the evidence for inventing functions from
the evidence for using primitives. The distinction
between an option and its constituent actions
also arises in [hierarchical reinforcement learning](https://arxiv.org/abs/1609.05140).
Varying how a path is written during training has
a parallel in [subword regularization](https://aclanthology.org/2020.acl-main.170/).
Here functions have fixed bodies and we observe
the actual actions the current search selected.

* Keep online candidate induction, support and
  selection on **expanded** paths in every arm.
  Keep the same feature sums for candidates given
  the same submitted program. Change the credit
  for primitives throughout practice, including
  the covariance used for the price estimates.
  Never revisit an old solution or use external
  correctness information.
* Primary **chosen** counts only the primitives
  in the submitted action sequence. This masks
  the internals of calls and counts arguments once
  per use in the sequence. Compare with the usual
  expansion and with drawing exactly as many
  occurrences uniformly without replacement from
  the expanded primitives of that answer. Also
  give one vote per distinct expanded primitive
  and try a fair coin per submission between the
  chosen and expanded encodings. Seed the draw
  and coin by practice order. Keep all contributions
  from other operations unchanged except as
  required by those rules.
* Use the [ungraded learner](traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
  with equal starting prices, learned inverses,
  25k practice on mine, the same three orders and
  96 functions. Measure 10k and 50k on training
  tune including practice and preparation. Check
  model reconstruction, grading and original
  decisions. Record the share of primitive credit
  removed and the share of lessons affected.
* Predict that counting the actual decisions
  increases solve by half a point on average
  and beats random thinning. Require both, no
  loss over half a point on either budget, no
  mean loss on 4+, and whole CPU and elapsed
  within 5% of expansion for further testing.
  Apply the same screen to the exploratory rules,
  then confirm any winner on excluded generators
  with search extended to cover both costs. Do
  not claim gains from tune alone. Prefix `res`.
  No dev or test. 2026-12-26 Pacific.
