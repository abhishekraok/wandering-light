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

## A new subject helps through both prices and functions

**Both changes helped when put in first or last.** On
fresh B requests after practicing A, 73.90% became
75.70%. Updated primitive prices contributed 0.89
points and the library with its call prices 0.92.
Neither accounts for two thirds. Reversing the order
of practice gave a different kind of evidence. On A
either swap alone recovered most of the deficit of
ending with A. Doing both added little.

All entries are percentage points at 100k. Each component
averages the effect of switching it first and last.
Interaction measures the change from switching a component
last instead of first. Intervals pair generating sources.

| Policy change and subject tested | Solve | Primitive prices | Library and prices | Interaction | Wrong | 4+ solve |
|---|---:|---:|---:|---:|---:|---:|
| B → BA on B | +1.80 | +0.89 [0.28, 1.53] | +0.92 [0.41, 1.46] | −0.15 [−0.61, 0.30] | −1.51 | +3.07 |
| BA → AB on A | +1.73 | +0.96 [0.02, 1.93] | +0.77 [−0.13, 1.66] | −1.40 [−2.30, −0.53] | −0.92 | +1.87 |
| A → AB on A | +0.40 | +0.42 [−0.36, 1.17] | −0.02 [−0.53, 0.46] | −0.18 | 0.00 | +0.18 |
| BA → mixed on A | +2.91 | +1.38 [0.56, 2.23] | +1.53 [0.72, 2.38] | −0.77 | −2.28 | +3.47 |

On B, prices gave +0.96 first and +0.81 last, the
library +0.99 first and +0.84 last. For 4+ they
contributed +1.34 and +1.73 in the average. On A,
moving from BA to AB gave +1.66 or +0.26 for primitive
prices and +1.47 or +0.07 for the library. A single
attribution order would be misleading. No dominant
component qualifies for the proposed intervention.

The first cost cross-check failed on returning an
input directly. The native solver recognizes this while
initializing, at zero attempts and zero charge. Copies
within an expression still cost three. Corrected the
checker, retained the completed cells and rechecked
them. Self-exchanges, original policies, charges, rule
alignment and independent grades passed. See
`launch/btmix.py`, `bg-mix.log`, `bg-recheck.log`
and `bg-results.json`. 2026-12-26 Pacific.

## Before matching the amount of new practice

Does practice on a different subject teach **more**
about B than the same amount of fresh B practice?
A positive change after more practice cannot establish
that. In particular, B includes numerical outputs of
list computations. A can teach intermediate steps even
when the required answer has a different type.

* In each of the original folds exclude every held-out
  generator. Use [one visible request per remaining
  generator](traced-unfinished-requests.md#transfer-survives-removing-relatives-the-scheduling-win-does-not).
  Keep the A/B subjects defined on the original shown
  variants. Independently shuffle each subject per
  order. Divide the smaller in half, rounding down,
  and take two disjoint blocks of that size from
  each subject. Compare B alone, B then fresh B, and
  B then A starting with exactly the same B. Reverse
  A and B. Compare with the same A and B interleaved
  at random and cut at the same boundary.
* Reuse the visible-only learner above, 25k per request.
  Keep every price and candidate statistic at the
  boundary. Match doubling and boundary updates.
  Deploy frozen at 100k on all variants in the
  excluded groups with the same three orders.
  Verify every intermediate estimate and independently
  grade. Record both clocks including preparation,
  training and deployment. Equal exposure may cost
  different amounts of computation.
* Primary on B is BA minus BB, and on A is AB minus
  AA. Also report improvements from the first block,
  AB vs BA and interleaving vs both orders, wrong
  answers, 4+ and 95% intervals paired by source.
  Predict adding A helps B but does no better than
  fresh B. Look for a benefit of diverse practice
  when the gain over same-subject practice reaches
  half a point, is positive for 4+ and has a positive
  paired lower bound. Require a separate control
  covering both clocks before a fixed-cost claim.
  No dev or test. Evidence prefix `bd` in the same
  directory. 2026-12-26 Pacific.

## Switching subjects helps but so does staying

![Transfer after equal blocks of practice](../reports/learning-value-20261221/return-to-practice.png)

**Both switches help on the original subject. Neither
clearly beats adding as much fresh practice on that
subject.** Practising lists (A) had the higher point
estimate both times. Both intervals for switching
versus staying include zero. Keep a mixture for a
general workload. This experiment gives no reason
to switch subjects deliberately.

| Test | Compare after a common start | Reference | New | Change in points | 4+ change | Wrong change |
|---|---|---:|---:|---:|---:|---:|
| Other outputs | BA vs B | 72.94% | 74.46% | +1.51 [0.73, 2.31] | +1.88 | −0.99 |
| Other outputs | BB vs B | 72.94% | 73.73% | +0.78 [0.03, 1.61] | +0.89 | −0.52 |
| Other outputs | BA vs BB | 73.73% | 74.46% | +0.73 [−0.08, 1.54] | +0.99 | −0.46 |
| Lists | AB vs A | 69.79% | 70.68% | +0.88 [0.07, 1.74] | +0.53 | +0.48 |
| Lists | AA vs A | 69.79% | 71.38% | +1.58 [0.56, 2.66] | +2.31 | −0.07 |
| Lists | AB vs AA | 71.38% | 70.68% | −0.70 [−1.73, 0.33] | −1.78 | +0.55 |

* BA minus BB was +0.61, +0.61 and +0.96 points
  in the three orders. AB minus AA was −0.55,
  −0.66 and −0.88. Each order uses the same held-out
  generators, which limits what that agreement says.
  Whole-job CPU and elapsed rose 10.03% and 6.84%
  for BA relative to BB. AB used 8.49% less CPU and
  6.84% less elapsed than AA. A sizeable part of the
  cost difference occurs at deployment.
* Across subjects, interleaving scored 73.02%, BA
  72.80% and AB 72.58%. The changes from BA and AB
  to interleaving were +0.21 [−0.34, 0.77] and +0.44
  [−0.10, 0.99]. On lists alone AB minus BA was
  −0.04 [−0.94, 0.86] and on other outputs −0.38
  [−1.09, 0.32]. The earlier order difference did
  not repeat here. Exposure, block size and the
  presence of related requests changed together.
* Checked exclusion by generator, actual search order,
  prefix state, updates, call prices, model arrays
  and independent grades. No interrupted stages.
  `launch/balanced.py`, `practice-quantity.log`,
  `bd-results.json`, `launch/plot-return-to-practice.py`.
  See the next question on [independent learners](traced-merging-skills.md).
  2026-12-26 Pacific.
