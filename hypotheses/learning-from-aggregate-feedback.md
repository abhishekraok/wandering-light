# How much feedback survives pooling by decision?

## Before learning with just the successful action counts

[Spot checks](learning-which-solutions-to-verify.md)
corrected many mistakes without making the
student solve more new problems. A teacher
who can check every program has another
option. Report only how many times each
operation occurred in successful answers.
A program with several calls contributes
to several groups. A single unknown grade
affects every call it contains.

[Learning from label proportions](https://jmlr.org/papers/v10/quadrianto09a.html)
and [generalized expectation](https://jmlr2020.csail.mit.edu/papers/volume11/mann10a/mann10a.pdf)
motivate learning from this information.
The [earlier grouping study](traced-learning-from-pooled-calls.md)
gave the student the set of successful
questions and hid their solutions. Here
the student has the solutions but has to
infer which lessons to believe.

* Reuse the unverified library and practice
  from the [priority comparison](learning-which-solutions-to-verify.md#feedback-helps-decide-when-to-use-an-invention).
  Use the same source exclusions and PCG fit.
  Both parties know the submitted programs
  and their action counts y after compression,
  excluding input reads. The only grade
  information is b = Aᵀs where A has a
  constant column and y, and s is the binary
  success vector. This includes the total
  successes. Compare the cost in bits with
  one bit per submitted answer. A column
  of total T needs ceil(log₂(1+T)) bits in
  this simple protocol. Count no other
  communication. This does not save checks
  or imply confidentiality.
* Infer probabilities q = sigmoid(Aw) by
  minimizing ∑ log(1+exp(Aw)) − bᵀw plus
  half the squared norm of w without the
  intercept. The gradient only needs b and
  the public A. Use the probabilities as
  weights on every call in the corresponding
  program. Try an alternate method with
  exact propagation first. A group with
  zero remaining successes or failures
  determines all its remaining labels.
* Compare giving every instance of an
  operation the success fraction of all
  its calls, a single global success rate,
  and shifting just the marginal prior of
  the unverified model using b. Compare
  using program length alone, and randomly
  permuting assignments to groups of the
  same length before **both** forming and
  interpreting b. Also compare receiving
  individual grades on a random subset at
  the same bit cost, trusting the rest.
  Seeds 941220 through 941222.
* Standardize the question coordinates over
  all submissions, even for weight zero.
  Check full grades under this convention
  alongside all earlier controls. Fit the
  grade predictor without reading individual
  grades. Reconcile action totals and test
  gradients independently. Freeze choices
  before diagnostic label errors and solve
  scores. Use the same 10k deployment and
  averaging over draws before intervals by
  source. Report wrong answers and 4+.
* Seek 70% of the 4+ solve gain of complete
  feedback using at most half its bits, an
  overall gain of 0.40 points and 0.50
  fewer wrong than trusting everything,
  with a gain over equal-bit random on 4+.
  Prefer the simplest passing method. Require
  confirmation at 100k if a method qualifies.
  Measure the grader, planning and fitting
  costs separately before any speed claim.
  No dev or locked test. Prefix `d28sn`.
  2026-12-30 Pacific.
