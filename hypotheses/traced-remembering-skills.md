# Does learning a new kind of computation damage the old skill?

## Before testing on fresh requests from the earlier subject, 2026-12-26 Pacific

[Changing the work](traced-stream-learning.md#transfer-depends-on-direction)
exposed asymmetric transfer into a new subject. What
happens when the old subject comes back? An agent
can lose access to a useful function, keep the function
but change how it searches, or benefit from a new way
of solving an old problem. Measure [backward transfer](https://arxiv.org/abs/1706.08840)
on **unseen** requests. An old question already solved
is never a new test.

* Use all three [training folds and orders](traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search).
  Within each practice fold put a request ID, including
  its variants, in A if any of its visible target
  stacks contains a list. Put the rest in B. Use
  the same observable distinction for analysis on the
  excluded groups. This differs from using a known
  generating solution to group variants. Keep those
  solutions out of learning entirely. Continue to
  exclude full solution groups between practice and
  scoring. Do not train on tune or dev.
* Start from equal prices and only the visible pairs
  with IDs. Use the ordinary 25k practice limit, the
  96-function growing library, doubling updates and
  backward rules from discovery. Compare practice on
  A then B, B then A, and a shuffled mixture of both.
  The sequential learner updates at the boundary and
  carries both its price statistics and candidate table
  into the second block. Keep the doubling schedule
  from the size of the actual saved prefix. Use the same
  seed for both blocks. This changes update times as
  well as the order relative to a shuffled mixture.
* Freeze after each subject and test every snapshot on
  all excluded requests at 100k with the learned rules,
  lazy execution, caching and lifting. Primary change
  on A is the solve rate after A then B minus the rate
  after A alone. Reverse both roles for B. Pool with
  one difference per request. Report each direction,
  wrong answers, 4+ and paired 95% intervals by source
  across all orders. Also compare learning the requested
  skill last vs first, last vs alone, and mixed vs
  alone. Reproduce the original mixed arm, inspect
  continuation state and independently regrade.
* Predict that A suffers more from intervening work,
  losing at least one point, with B retaining its
  accuracy to within a point. Look for mechanisms if
  either direction changes by at least a point with
  the same sign on 4+ and an interval excluding zero,
  or if the fully trained orders differ by this much.
  If the new subject helps, localize **positive**
  transfer by the same rule. Otherwise avoid adding
  a forgetting mechanism.
* Measure training plus deployment CPU and elapsed
  for the actual policies. Evaluating each snapshot
  costs extra in the experiment. Combining whichever
  snapshot learned a given subject first is an
  attribution diagnostic. It has no standalone timing
  or fixed-cost claim. Before proposing a new policy
  require a live test against mixed practice at equal
  or lower cost on both clocks with a positive paired
  lower bound and an improvement on 4+. No dev or
  locked test. Evidence prefix `bt` in
  `checkpoints/learning-value-20261221/`.
