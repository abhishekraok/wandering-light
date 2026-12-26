# Can a learner repair guesses while building its first library?

## Before comparing feedback on one pass, 2026-12-25 Pacific

The [counterexample student](traced-counterexample-teacher.md)
uses successive full passes, learning prices, inducing a library
and revisiting earlier mistakes. The [growing library](streaming-function-discovery.md)
can instead start with uniform prices and update from each batch
of first submissions. Test whether most of the value of correction
can be obtained during that one pass. Does the system learn more
from fixing a rejected guess than from discarding it?

* Use exactly the [disjoint source stream](traced-stream-learning.md),
  one frozen solver per batch and no more than 50k attempts per
  mining request including restarts. Lifted vocabulary, equal
  initial prices, doubling updates, ridge, growing library and a
  final update. First use [self-taught backward steps](traced-learning-without-requests.md)
  with lazy cached search, 10% joins, order 0. No training on
  tune or dev. Never query the locked test.
* Compare learning from submissions, learning from verified
  successes alone and learning after a counterexample. The
  last learner first answers from shown examples only. When
  an answer is wrong, append a failed **training** example
  to the synthesis constraints and try again with the remaining
  budget. Repeat while budget and evidence remain. This follows
  [counterexample-guided synthesis](https://people.csail.mit.edu/rishabh/papers/sygusFMCAD13.pdf).
  Always predict prices from the original task and fit the same
  representation. Compare giving the training solver extra
  pairs upfront instead. Only the submissions arm is ungraded.
  The others use training labels, never inference feedback.
  A corrected training program can be a label but cannot count
  as the initial answer. Report initial accuracy separately.
* Expect fewer mistaken patterns to become functions. Measure
  how often a repair succeeds, where a new function is used,
  and transfer to 4+ steps. Predict the main gain over discarding
  mistakes on harder problems. Compare **frozen** models on tune
  at 10k and 50k using shown examples only, with identical search
  and independent regrading. For a candidate that gains at least
  a point over either form of imitation, improves 4+ there and
  loses at most half a point at the other cap, repeat in orders
  1 and 2. Include handwritten joins, no function growth, a cheaper
  mining budget and the earlier multipass student as controls for
  a survivor. Distinguish feedback from a better search prior.
* Charge full mining, discovery and evaluation including grading
  to one deployment. Give a cheaper comparison 25%, 50%, 100%
  more deployment attempts, then double further to cover median
  CPU and elapsed. Also report amortized costs across deployments.
  Confirm on held-out training groups, refitting each vocabulary.
  Require positive paired evidence by source against an appropriate
  control before considering any new dev comparison. Keep these
  tests separate from the frozen ungraded comparison.

Evidence under `checkpoints/learning-value-20261221/` in the
main checkout.

## Correcting a training mistake helps on later requests

![Corrections during training](../reports/learning-value-20261221/training-repair.png)

**One pass with repairs gives 70.33% at 10k and 74.11%
at 50k on tune.** The ungraded learner gets 68.38% and
72.16%. The gain at 50k fell from +3.09 points on the
first order to +1.95 on average. This clears the screening
rule. It leaves open whether the gain pays for the extra
training. Most of the value of corrections shows up **after**
the stream. The gain on first attempts during learning is
+0.19 [−0.32, 0.72].

| Feedback during training | First answers | Correct after training search | 10k tune | 4+ | 50k tune | 4+ | CPU s incl. 50k | Elapsed s incl. 50k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Imitate submissions | 71.86% | 71.86% | 68.38% | 54.28% | 72.16% | 62.83% | 109.5 | 26.5 |
| Discard mistakes | 71.85% | 71.85% | 68.38% | 52.80% | 72.51% | 62.54% | 108.8 | 26.6 |
| Repair mistakes | 72.06% | 80.73% | 70.33% | 56.34% | 74.11% | 64.60% | 144.1 | 31.1 |
| Give extra pairs upfront | — | 81.62% | 70.68% | 56.64% | 74.34% | 64.90% | 196.7 | 38.0 |

* The repair learner attempted a correction on 17.32%
  of requests. It succeeded on 50.05% of those. A repair
  contributed a verified solution for 8.67% of all requests.
  Shown examples determined every original submission.
  The upfront comparison used extra pairs even before its
  first attempt. Its training yield cannot measure how
  well it would have served the incoming requests.
* At 10k the gain from repair is +1.95 [0.23, 3.88] vs
  submissions and +1.95 [0.46, 3.60] vs discarding.
  At 50k it is +1.95 [−0.11, 4.01] and +1.60 [0.00, 3.32]
  respectively. Against discarding, the 50k changes by
  order are +3.78, −0.69, +1.72. These are paired 95%
  intervals over source programs, keeping orders together.
  At 50k the share of tune requests solved using a learned
  function rises from 30.93% under submission feedback to
  34.71% with repairs. Function use alone cannot establish
  its contribution.
* Compared with the upfront method, the repair learner
  saves 26.72% CPU and 18.20% elapsed at 50k for a score
  difference of −0.23 [−1.09, 0.59]. The amounts include
  discovery, learning, corrections, grading and deployment.
  Both methods fit the original task representation.
  Only training problems get extra supervision.

All initial submissions and final solutions were audited
separately. The first search cap includes all restarts,
and no initially correct program changed. See
`launch/{repair.py,repairfirst.py,raevidence.py}`,
`launch/correction-ra{0,1,2}.sh`, `ra-summary.json`,
`ra-repeats.json`, `ra?-repair*.rows.jsonl` and
`audit-ra*.json`. The figure uses `launch/plot-training-repair.py`. The repairs follow the existing
[training challenge](../experiments/traced_fragments/run.py).

### Before reducing the training cost, 2026-12-25 Pacific

Test if early corrections are enough. At 10k and 2k training
attempts per request, compare repairing, discarding mistakes,
imitating and taking all extra pairs upfront. Keep one pass
and the original deployment caps. At 50k and 10k training
attempts include repairs without a growing library, with
handwritten joins or with forward training only. Deploy the
latter with discovered rules, as suggested by the
[training swap](traced-learning-without-requests.md#the-rules-help-when-solving-the-new-question-2026-12-25-pacific).
Also swap the deployment rules for the full learner. Compare
with [the earlier student](traced-counterexample-teacher.md)
using the same search and handwritten joins. Reuse measured
training bills for frozen controls. Try order zero first,
then repeat promising cheaper training settings on orders
one and two. To advance a cheaper method require it to stay
within one point on average of 50k repairs at both deployment
caps and reduce both total clocks by 10%, or win at least a
point at one cap, improve 4+ there, and lose no more than
half a point at the other cap. Choose by mean solve rate
then CPU, preferring fewer components within half a point.

Confirm full repairs against discarding, submission imitation,
handwritten rules and the multipass student on the excluded
training groups regardless. Add the best cheap method and its
matched controls if it passes. Refit from scratch inside
each fold. Use fresh training jobs with no evaluation
examples. Report score by original reference length.
Pay for all training work on each fold, including discovery
at most once. Cover costs as registered above. Require
at least one improvement with positive lower paired bound
at covered cost and positive change on 4+ for a dev test.
Report the comparison against the earlier corrected student
even if it wins. No locked test.
