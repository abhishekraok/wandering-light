# Can a learner recognize a state by how future answers change?

## Before learning transitions from program queries

[Local edits](traced-learning-local-changes.md) keep
the last input to update an answer. [Predictive
state](traced-learning-predictive-state.md) remembers
answers after possible continuations. Try keeping
a finite state identified solely by the **changes**
a continuation causes. For example a running total
alternately adding and subtracting items can have
any current answer. The change on one more item
can still tell us which of two states we are in.
This is related to [learning sequential transducers
with observation tables](https://arxiv.org/abs/2104.11758).
Here all nonempty histories should produce an
answer. We have queries and finite tests only.

For each continuation compare the answer now
and after the continuation. Keep their difference
for numbers. For sequences cancel the common prefix
and store what to remove and append. Also try the
opposite end. Refuse an edit if the part to remove
is absent. A state is a row of such edits. It
need not encode the answer itself. Initialize the
answer from a singleton and keep it separately.

* Begin with no distinguishing tests. Use a real
  history as representative for each distinct row.
  For every possible next symbol ask for the change
  and the row after extending the representative.
  Grow the set until every transition and singleton
  has a destination. Fail if the teacher declines.
* A failed rollout reveals a missing distinction.
  Take the first prefix that breaks. Along that
  rollout compare the changes for the remaining
  suffix from each arrival history and its chosen
  representative. An arrival is a singleton or
  the previous representative plus one symbol.
  Add the shortest suffix that distinguishes a
  merged pair and retain both histories. Require
  real progress, at most eight states and at most
  half the complete singleton and pair table in
  distinct questions per direction. Audit replay
  of all questions. A refused computation is no
  evidence for a replacement.
* Use the [old and new program inventories](traced-testing-replacements.md#new-programs-allow-fewer-replacements)
  from search on stack, numeric Python and text.
  Cover their wide alphabets. No reading the code
  or grades. Compare each to the single state,
  remembering the last symbol with the full pair
  table, and identifying states from **answers**
  instead of changes. That control includes the
  current answer and uses absolute transitions.
  Use the same visible checks including repeated,
  random and alternating streams. Also check
  controlled examples with switches and delayed
  effects. Freeze the choices before checking
  every ordered pair and independent random,
  repeated and alternating prefixes through 32,
  with longer prefixes through 64 separately.
  Count both incorrect and unavailable answers.
* I expect a gain over a single state on text
  and a smaller table than remembering the last
  symbol. For further work require 100% precision
  through 32 and either 2 points of confirmed
  coverage beyond one state on the newer programs
  or matching the pair table with 50% fewer
  questions on a domain where one state misses
  at least a point. Count unsuccessful searches.
  For any gain inspect whether the new state can
  be read directly from the last item. No dev
  or test. Evidence under
  `checkpoints/learning-value-20261221/`, prefix
  `d28hi`, seed 521947. 2026-12-29 Pacific.
