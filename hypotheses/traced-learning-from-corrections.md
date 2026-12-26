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
