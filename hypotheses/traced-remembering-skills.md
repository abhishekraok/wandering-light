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

## Practising the other subject helps on return

![Later practice on lists helps on other requests](../reports/learning-value-20261221/transfer-back.png)

**The expected forgetting did not show up.** After the
solver learned to produce lists, it improved on unseen
requests from its previous subject, from 73.90% to
75.70%. Gains were 1.57, 2.18 and 1.66 points by order.
On longer programs the gain was 3.07 points [1.28, 4.93].
In the reverse direction the point estimate also rose,
but the change is uncertain. There is no reason here
to add a separate defense against forgetting.

| Tested subject | Alone | After the other subject | Change, points (95%) | 4+ change | Wrong before | Wrong after |
|---|---:|---:|---:|---:|---:|---:|
| List outputs (A) | 73.03% | 73.44% | +0.40 [−0.49, 1.27] | +0.18 | 16.67% | 16.67% |
| Other outputs (B) | 73.90% | 75.70% | +1.80 [0.99, 2.66] | +3.07 | 20.72% | 19.21% |
| Pooled by request | 73.52% | 74.70% | +1.19 [0.58, 1.80] | +1.54 | 18.93% | 18.09% |

A means at least one shown output under this source ID
contains a list. The solver may still receive list
inputs in B. The pooled comparison selects snapshots
by tested subject, which is a diagnostic. The policies
that can serve the entire workload are below. Each pays
for training and one 100k deployment per fold. Costs
are relative to ordinary mixed practice.

| Practice order | All | 4+ | A | B | Job CPU | Elapsed |
|---|---:|---:|---:|---:|---:|---:|
| Lists only | 72.77% | 57.30% | 73.03% | 72.57% | −3.35% | −1.88% |
| Other only | 67.90% | 49.49% | 60.30% | 73.90% | −22.17% | −17.29% |
| Lists then other | 74.88% | 59.88% | 73.44% | 76.02% | +9.76% | +14.27% |
| Other then lists | 73.94% | 57.82% | 71.71% | 75.70% | −1.67% | +4.74% |
| Mixed | **75.13%** | **60.11%** | **74.61%** | 75.53% | — | — |

* **Practising last does not secure a skill.** On list
  requests BA lost 1.73 points [−3.17, −0.30] against
  AB, with losses in each order. BA lost 2.91 points
  [−4.17, −1.70] against mixing on those requests.
  On B either order did about as well as mixing. Overall
  AB trailed mixing by 0.24 [−0.89, 0.41].
* Continued practice changes both experience and cost.
  These contrasts compare skills on unseen requests.
  They do not demonstrate a gain at equal compute or
  isolate subject order from update timing. Mixed
  trajectories and exported arrays matched the earlier
  results. Checked the state carried into the second
  block and independent grades throughout.
  See `launch/backward_transfer.py`, `bt-results.json`,
  `transfer-after-return.log` and `launch/plot-transfer-back.py`
  under `checkpoints/learning-value-20261221/`.
  2026-12-26 Pacific.

## Before separating prices from inventions

Both the positive transfer to B and the cost of putting
A last crossed the thresholds. To diagnose them, keep
the deployed question and search budget fixed at 100k
and compare the original policy, the new one, and
both ways of exchanging their prices and functions.

* First compare B to BA on B and BA to AB on A. Also
  compare A to AB, and BA to mixed because of the
  particularly large loss on A. Use both subjects and
  pooled rates for each contrast. Test the same folds
  and all orders with independent regrading. Check
  self-exchange for every model on one order and fold.
* Use [the earlier intervention](traced-learning-during-service.md#an-update-helps-through-both-prices-and-functions).
  Each whole policy normalizes and rounds its own prices.
  Keep function definitions, ordering and call prices
  together. Take the primitive prices from the other
  policy. Average the contribution of each block with
  it swapped first and last. Report both orders, the
  interaction, 4+ and wrong answers.
* Predict that list practice helps B mostly by adding
  useful functions. For a dominant contribution require
  at least two thirds of the total, a positive paired
  lower bound and the same direction in both swap orders.
  If functions qualify, test whether the gains actually
  need newly introduced code. If original operation
  prices qualify, check whether training examples change
  global frequencies or conditional predictions. These
  combined policies compute both sets of prices for
  diagnosis. No efficiency claim, dev or test. Private
  prefix `bg` in the same evidence directory.
