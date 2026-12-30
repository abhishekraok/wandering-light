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

## Other callers prevent a mistaken commitment from spreading

![Operation recovery when the demonstration can be wrong](../reports/learning-value-20261221/recovering-a-function-from-conflicting-calls.png)

**Soft evidence recovered 89.84% of whole
programs**, up 10.61 points [8.95, 12.38]
over one pass and 7.09 [5.12, 9.13] over
keeping the first consistent assignments.
But **counting supporting callers recovered
89.22%**, only 0.61 [−1.05, 2.29] behind.
Use counting as a serious control. These
programs have known wiring and shared IDs.
This measures recovery, not solve rate.

* With only multi-operation lessons, 13.13%
  of submitted programs failed the selected
  fresh test. Matching exhausted its limit
  on 7.76%, and 2.59% had no possible
  implementation in the bounded matcher.
  These last two rates average over training
  complements. Neither group contributed
  evidence. An initial audit incorrectly
  assumed that an impossible match always
  indicated a bad submission. Individual
  replay found that 0.06% of all programs
  passed the fresh test but exceeded the
  native fuel allowance on a call. No
  guesses changed.
* Hard propagation rejected 13.59% of the
  remaining callers as contradictory.
  Reversing the order raised that to 22.72%
  and dropped recovery from 82.75% to
  73.37%. On clean examples from search
  both orders recovered 94.14%, ahead of
  90.34% with the soft rule. Applying the
  soft rule on fresh tests and scoring only
  independently verified programs gave 91.49%.
* On fresh multi-call lessons the soft rule
  recovered 95.67% of calls. At 99% belief
  it assigned 91.87% with 100.00% observed
  precision. Counting assigned 73.01% at
  the same observed precision. Each caller
  adds one log unit if the candidate can
  appear at every use separately. The scales
  are arbitrary and the cutoff is not a
  matched comparison. Including the same
  caller's own evidence recovered 89.89%
  of programs. No gain from excluding it.
* Including single-operation lessons raised
  counting to **92.52%** vs **90.17%** for
  soft evidence, a 2.35 point lead [0.96,
  3.78]. With all clean lessons the same
  comparison was 92.57% vs 90.84%. Study
  when a confident implementation is useful
  before paying for a solver.
* Checked complete derivations, message
  derivatives and missing evidence separately.
  Regraded all submitted candidates with
  calls after freezing, including conflicts.
  Intervals pair generating sources and
  hold the observation draw fixed.
  Registration `e91b7938`. 2026-12-30 Pacific.

Under `checkpoints/learning-value-20261221/`
see `d28ss-key.json`, `d28ss-0-observations.pkl`
and its counterparts, `d28ss-frozen.json`,
`d28ss-results.json`, `d28ss.log`,
`d28sslearn.log`, `d28ssscore.log`,
`d28ssverify.log`. Code under `launch/`
includes `d28ssteach.py`, `d28iftree.cpp`,
`d28sscore.py`, `d28sslearn.py` and
`d28ssverify.py`.

## Before matching how often each learner commits

A fixed error floor makes very specific
lessons difficult to hear. Suppose a
caller works with probability m under
uniformly sampled choices. Even if a site
greatly improves the odds of success, the
other unknown sites may leave that probability
far below 1%. Compare the signal to m.

* Reuse the frozen graphs, treating sites
  as independent in the local sum. Given
  conditional success q and the uniform
  chance m **for that caller**, send
  0.1 + 0.9 q/m. This is a model in which
  a mistaken caller gives the result of a
  random implementation. Use the original
  iterations and exclusion, and compare no
  exclusion. Test one pass as well. Include
  a control with one geometric mean m across
  all lessons and a shuffle of m within call
  count. Check the old fixed floor and simple
  vote count. Add a cheaper baseline that
  ranks by the fraction of feasible choices
  eliminated at each site, giving no weight
  to agreement that was inevitable.
* Compare top guesses as before. Also sort
  calls by the difference between first and
  second log scores, programs by their
  weakest site. Unknowns last, share a
  boundary tie uniformly. Measure precision
  committing on 90% of calls and 80%
  of whole programs for every method. Check
  95% and 90% as well. For the two counting
  methods include normalizing the margin by
  the number of supporting lessons for the
  winner. These compare rankings, without
  a claim that probabilities are calibrated.
* Seek at least two points of whole program
  recovery over both soft and count on
  noisy multi-operation lessons, a gain on
  the comparison including simple lessons
  and no reduction in call precision at
  90%. For a claim about **choosing** which
  programs to trust look for at least 50%
  fewer errors at 90% coverage than either
  counting rule, with at most 1% wrong
  among committed programs. Confirm on
  new draws before a time comparison.
  No deployment grades. Seed 941265.
  Prefix `d28st`, 2026-12-30 Pacific.
