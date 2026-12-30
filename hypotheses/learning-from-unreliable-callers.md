# What can a broken caller teach about a shared function?

## Before asking other callers for evidence

A program found by search may fit a demonstration
and fail on a new input. Imagine knowing the
call tree and which programs use the same
functions, but no function names or intermediate
results. Which part of an apparent failure
should we blame? A wrong caller can make a
[shared menu](traced-learning-shared-choices.md)
eliminate the right function everywhere. Try
sending soft evidence along the calls.

### What the learner knows

* Start with ordinary fixed 100k practice
  (`d28ax0`) on the original mining pool and
  previously used disjoint source folds. Use
  **all** submitted programs with an operation,
  before grading. Supply only types and wiring
  as in the [anonymous tree experiment](traced-learning-coupled-choices.md),
  with one stable random ID per operation.
  No clue that the names are one to one.
* Supply a single pair from the withheld
  **training** examples to illustrate what
  the caller should do. This pair did not
  select the program. It can contradict it.
  Parallel control uses one of the displayed
  pairs, which always agrees with the search
  answer. Choose uniformly with seed 941264.
  Keep all grades, the identity key and other
  examples from the learner. Omit all lessons
  with a single operation for the primary
  trial. Also check using every lesson.
* Use the original 100k match limit on
  applications per lesson. Distinguish no
  possible derivation from unfinished work.
  Neither supplies a vote. Use every completed
  matching derivation in a packed graph.
  Split before passing evidence between callers.

### How the learner assigns credit

Adapt the [sum-product algorithm](https://cba.mit.edu/events/03.11.ASE/docs/Loeliger.pdf)
to the possible executions. Start each ID
uniform over functions of its argument types.
For each site and candidate compute the
probability that the caller succeeds given
that choice, under distributions for the
other sites inferred from **other callers**.
Sum over accepted programs, multiplying
weights along edges. A reverse pass gives
all the conditional probabilities at once.

* Give a candidate likelihood 0.01 plus
  0.99 times that probability. Multiply
  likelihoods over callers. Use eight rounds,
  averaging old and new log messages equally
  after the first. A repeated name is an
  approximation. Treat occurrences as
  independent in the local sum, exclude all
  messages of that caller on the return trip,
  and average its log messages for that name.
  Cycles and the error floor also preclude
  interpreting the result as an exact posterior.
* Compare one pass, no exclusion of the
  caller's own evidence, floors 0.001 and
  0.1, and counting the callers supporting
  each candidate without propagating anything.
  For a hard control apply ordinary constraint
  propagation in input order, discarding an
  inconsistent new constraint and keeping the
  old conclusions. Include reverse order.
  Test messages by exhaustive enumeration on
  small graphs and check constraints against
  the true operations after freezing.

### What would count as learning

On programs from excluded sources, ask if
the learner can identify the operation at
each call and recover the entire program.
Include all submitted programs with calls,
whether correct or wrong, and show verified
programs separately. A top guess uses menu
order to break ties. Report accuracy at
99% confidence and the fraction recovered
without error at that cutoff. Score an
unknown ID as unrecovered. Compare by
generating source.

Expect soft propagation to gain at least
three points in whole program recovery over
one pass and two over both hard orders with
noisy multi-call lessons. Seek at least 98%
call precision on confident guesses. Compare
also to simple support counting before using
the result to teach a solver. Measure the
error rate in the new lessons, the share
leading to contradictions and loss relative
to clean lessons. These are identification
tests. A downstream recommendation needs
search from scratch and measured costs.
No tune, dev or locked test. Prefix `d28ss`.
2026-12-30 Pacific.
