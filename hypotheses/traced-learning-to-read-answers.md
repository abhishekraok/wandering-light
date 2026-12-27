# What can a new procedure learn by asking old ones?

## Before teaching a nonlinear combination

Imagine that every procedure the learner already
knows is answering requests on a shared stream.
An expensive new routine arrives. How often can
the learner predict its answer with at most one
arithmetic instruction on the old state? How many
labels would it need to find that instruction?

[Linear combinations of the old predictions](traced-learning-predictive-state.md#an-unseen-procedure-can-use-the-old-state-directly)
helped little beyond the old answers. [Searching
for hidden state](traced-learning-updates.md) let
the system recover an integer mean. Try nonlinear
arithmetic and a wider set of donors, with separate
controls. [Zhong et al.](https://www.cs.jhu.edu/~jason/papers/zhong%2Bal.arxiv22.pdf)
use information gain for active disambiguation.
Here construct a finite set of candidate programs
and ask where two possible programs would disagree.

* Use the frozen splits by procedure from the
  [readout study](traced-learning-predictive-state.md#an-unseen-procedure-can-use-the-old-state-directly).
  Only functions outside the current held-out third
  donate state. Use the original scalar procedures
  from ungraded practice as new black boxes.
  Include failures and partial procedures. Do not
  inspect a new teacher's program when fitting.
* Compare available current answers from learned
  linear machines, answers plus predictions of
  continuations, answers including the earlier
  [singleton updates](traced-learning-to-merge-answers.md),
  and everything together. As a fixed control take
  length, sum, their squares and parities. Add a
  stronger control with the first and last item,
  minimum, maximum, sum of squares and counts of
  even and positive items. No fresh question to a
  donor. Compare to using one coordinate directly.
* The same arithmetic menu in each case consists of
  identity, absolute value, negation, addition,
  subtraction, multiplication, floor division,
  remainder, minimum and maximum. Include zero, one
  and two. Form a panel of short unlabeled sequences
  on the existing integer alphabet. Keep expressions
  defined throughout the panel, one representative
  per behavior, preferring direct answers and shorter
  expressions. Set aside inadmissibly large integers
  before multiplying. Record exclusions.
* Measure what **could** be identified given the
  entire panel. Independently, choose the next label
  to minimize the expected number of remaining
  behaviors under a uniform prior on them. Break ties
  by panel order. Compare asking the same questions
  in random order and a fixed order determined
  before seeing any label. Stop when nothing or
  one behavior remains, and confirm that one or
  reject it on all remaining panel positions for
  an exhaustive reference. Also evaluate stopping
  after the first unique survivor, which can be
  wrong. Include failed attempts in the average
  number of requests. Hold the actual new procedure
  out of all question design.
* Freeze predicted answers before checking fresh
  random prefixes, long constant and alternating
  streams. Require an exact defined answer on
  every check. Report acceptance, confirmation
  among accepted, coverage over the full collection,
  and the extra coverage on procedures **neither**
  older method recovered alone. Use all three
  partitions. This tests teaching and execution,
  separate from a solve claim on new dev problems.

I expect the added nonlinear states and one
instruction to recover at least 10% of the previously
unrecovered procedures, and fewer than five points
of advantage over the stronger fixed features.
Pursue active selection if it costs at least 20%
fewer questions than random with at most one
point lost, and at least 95% confirmation among
early acceptances. If the fixed order achieves the
same savings, prefer it. Check what actually
transferred before any new timing claim.

Prefix `wna`. 2026-12-27 Pacific.
