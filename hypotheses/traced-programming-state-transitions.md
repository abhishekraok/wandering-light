# Can a learner turn discovered states into programs for new inputs?

## Before labeling a transition by the question it answers

A [learned finite state](traced-learning-changes-of-state.md)
says how an arriving item changes an answer. So
far it uses a lookup table per item. A new
number has no entry in that table. A natural
next step is to write a program describing each
column. But state names are arbitrary. Instead
of predicting an index, try predicting what
that state **would do** on a few future inputs.
This uses [learning programs for response
columns](traced-learning-predictive-state.md#sharing-differences-improves-recovery-with-less-search)
with discrete states and additive updates.

* Take all integer-output procedures on lists
  of numbers in the old and new stack and
  Python inventories. Learn from inputs −6
  through 6 only. Use varied lengths, random,
  alternating and repeated streams with the
  repeated-symbol check. Allow eight states
  and the full small-alphabet queries needed.
  Compare a single state with the same tests.
  Take all draws in the varied check. No use
  of the larger alphabet to choose programs.
* Each state needs a function of the new item
  for the change in answer and one for its
  next state. Include initialization, which
  predicts the first answer directly. Label
  a destination either with its original
  index, by permuting those indices, or with
  its vector of edits for the suffixes that
  identified the state. A prediction that
  names no state makes the proposal fail.
  Use the public centered unary learner and
  the original primitive student library for
  each encoding separately. Share identical
  columns within a fit. Verify reconstruction
  of every small table and account for errors,
  rejected teachers and search attempts.
* Freeze before exploring new symbols. Require
  complete transitions on −50 through 50 and
  compare every pair and fresh random, repeated
  and alternating prefixes through 32 to the
  original procedure. Report missing teachers
  and errors separately. Include a diagnostic
  with teacher calls on those new symbols,
  using only the original representatives and
  questions. The diagnostic may identify missed
  states. It cannot repair any submitted fit.
  Show all rates over the whole inventory as
  well as precision among offers.
* Predict executable transitions will beat one
  state on stack. Look for 2 points of extra
  recovery at 95% precision on new programs
  in either domain. Credit the representation
  by edits only if it beats both index versions
  by a point or saves 20% of synthesis attempts
  without a coverage loss. Check long cases
  and precision separately before any timing
  claim. These programs are discovered by
  search on training sources. No dev or test.
  Prefix `d28hp` in
  `checkpoints/learning-value-20261221/`,
  seed 625917. 2026-12-29 Pacific.
