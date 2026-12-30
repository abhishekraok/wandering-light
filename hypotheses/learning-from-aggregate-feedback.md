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

## Overlapping groups teach more than a random subset of grades

![Comparing totals with individual grades](../reports/learning-value-20261221/pooling-grades-by-action.png)

**The strongest pooled feedback reached
71.02% vs 70.40% for random grades at
the same bit cost**, up 0.62 points [0.07,
1.17]. It used **61.60%** of the bits to
send every grade, missing the 50% target.
Both parties know the solutions. The teacher
still had to grade every submission.

* Repeatedly marking every grade settled by
  a unanimous group identified 24.83% of
  submissions, with 100.00% accuracy there.
  On the rest, fit the remaining successful
  counts with the logistic model and use each
  program's probability as its weight. This
  reduced squared grade prediction error by
  36.80% vs using the success rate, compared
  with 31.65% from the fit alone. Full
  prices reached 71.31% using all grades.
* Against trusting every answer, this gained
  0.54 points [−0.10, +1.16], reduced wrong
  answers by 1.12 [0.53, 1.75] and gained
  1.40 [0.14, 2.65] on longer programs.
  This keeps 76.92% of the long-program
  gain from checking prices. Changing the
  normalization alone changed 4+ from
  53.93% to 53.65% at full feedback.
* Assigning each call its own operation's
  success fraction reproduced the successful
  action totals exactly and reached 70.82%.
  Grouping by compressed length alone used
  5.17% of the bits but tied trust at 70.48%.
  The plain logistic learner reached 70.92%
  with the real groups vs 70.69% with a
  shuffle within length. The shuffled learner
  did not have the unanimity step.
* Same ordinary 100k practice, 10k deployment
  on excluded training sources, fixed question
  scaling on all submitted fits unless noted.
  Average draws within each control, then
  pair by generating program. Message sizes
  averaged over training complements. Checked
  gradients against individual observations
  and finite differences, propagation against
  small exhaustive systems, and every transmitted
  total and reference decision before scoring.
  No timing or deployment recommendation.
  Registration `636fb0f6`. 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/` for
`d28sn-feedback.json`, `d28sn-frozen.json`,
`d28sn-results.json`, `d28sngrid.log`,
`d28snscore.log` and under `launch/` the code
`d28sncore.py`, `d28snteach.py`, `d28sngrid.py`
and `d28snscore.py`.

## Before charging for what the receiver still needs

Many calls already have a known grade as
soon as early totals arrive. Can discovering
those labels make communication cheaper too?
Preserve the earlier result and criterion.
The simple format failed. Test a different
lossless message for the same totals.

* Start with the success count, in fixed
  width. Visit action columns by increasing
  total calls with stable ties. Given the
  number of successes still unknown,
  count the ways each remaining call total
  could arise under uniformly assigned
  successes. Include repeated occurrences
  of an action inside the same program
  together. After sending a total propagate
  labels settled by all totals so far, to
  closure. Remove their contributions for
  the next prediction. No need for the model
  of unlabeled rows to be true for decoding.
* Use [arithmetic coding](https://web.stanford.edu/class/ee398a/handouts/papers/WittenACM87ArithmCoding.pdf)
  to send the sequence. Allow finite precision
  on the probabilities with positive mass on
  every possible symbol. Compare uniform
  ranges, no propagation and the original
  column order. Check decoded totals, forced
  labels, refitted weights and the original
  10k decisions. Enumerate small examples to
  check the probabilities and both codecs.
* For the individual comparison also give
  the success count. Rank the grade string
  in a shared random order among strings
  with that count. Send only as many leading
  bits of the rank as fit in the remaining
  space. Learn every grade in the common
  prefix of the possible completions. Give
  the rest their remaining success fraction
  or trust them entirely. Count both methods
  in bits, excluding common framing, and show
  the cost relative to the **compressed** full
  label string as well. Seeds as before.
* Repeat the earlier screen using this cost
  and the stronger of the two individual rules
  by 4+ at 10k. Compare also to forced labels
  alone with the remaining success fraction,
  and to propagating the shuffled groups.
  If the message fits 50% of the original
  bits and the learner passes as before,
  run 100k. Require a positive gain on 4+
  over trust and compressed individual labels,
  0.50 points fewer wrong than trust and
  at least half the long-program gain from
  checked prices at 100k. Look for a positive
  95% lower bound before preferring the
  pooled lesson. No speed claim or new
  sources. Prefix `d28so`, 2026-12-30 Pacific.

## Compressed individual grades narrow the gap

![Compressed individual and pooled feedback](../reports/learning-value-20261221/how-much-feedback-fits.png)

**At 100k, teaching with operation totals
solved 75.55% vs 75.40% with individual
grades in the same space.** The gap is
+0.15 points [−0.36, +0.65]. The rule
passed both point estimate screens. The
intervals do not support favoring it over
compressed individual grades.

* Average size was **49.97%** of a bit per
  submission, ranging from 49.50% to 50.21%
  across training complements. A uniform
  range used 55.08%, using the predicted
  frequencies without resolving known
  labels used 52.95%, and resolving in the
  original action order used 52.10%. All
  these encodings recover the exact same
  totals.
* Compressing every individual label used
  74.33%. Thus the message used 67.25%
  of the compressed full cost on average.
  With exactly those bits a prefix of the
  rank of the individual labels determined
  66.86% of them. Giving the rest the
  remaining success rate worked better than
  trusting them, at both search limits.
* At 10k the comparison to that stronger
  control was +0.26 [−0.28, +0.80] overall,
  +0.37 [−0.66, +1.42] on 4+. At 100k
  the latter gap was +0.37 [−0.65, +1.41].
  Relative to trust, 100k gained 1.26
  [0.00, +2.61] on 4+, retaining **64.29%**
  of the gain from checking prices. Wrong
  answers fell by 0.93 [0.29, 1.55] overall.
* At 100k, shuffling the groups within length
  reduced 4+ by 1.50 [0.38, 2.69]. This
  control also used fewer bits. Resolving
  certain labels and using the remaining
  success fraction alone reached 60.11%
  vs 61.24% on 4+. Some of the information
  seems to come from mixed groups.
* Same excluded training sources as before.
  Average over draws before 95% intervals
  paired by source. Verified decoding with
  enumeration and checked all real messages,
  known labels, weights and the earlier
  decisions. The 100k run used the frozen
  10k messages. No checks or runtime savings
  established. Keep individual grades when
  available. Registration `51331812`.
  2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28so-feedback.json`, `d28so-frozen.json`,
`d28so-results.json`, `d28sp-frozen.json`,
`d28sp-results.json`, `d28sogrid.log`,
`d28soscore.log`, `d28sp.log`, `d28spscore.log`
and under `launch/` see `d28socore.py`,
`d28soteach.py`, `d28sogrid.py`, `d28soscore.py`,
`d28spgrid.py` and `d28spscore.py`.
