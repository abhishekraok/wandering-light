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

## Learning the state is easier than writing the update

![Recovery and synthesis effort across state labels](../reports/learning-value-20261221/programs-for-new-symbols.png)

On **new stack** procedures, the original indices
raised exact recovery from **3.68% to 6.99%**.
Precision was 100.00% for each student in both
new inventories. Asking the teacher to fill in
updates with the discovered states got 23.53% on
stack and 15.91% on Python. This is a diagnostic
that gets to see the new symbols. It checks
how much is left to gain by improving the
programs for individual items.

| Integer outputs | One state | Index | Permuted | Future edits | Teacher updates, one state | Teacher updates, learned state |
|---|---:|---:|---:|---:|---:|---:|
| Earlier stack | 18.95% | 24.60% | 24.60% | 24.19% | 31.45% | 37.90% |
| Earlier Python | 16.27% | 27.18% | 27.18% | 27.18% | 17.46% | 30.16% |
| New stack | 3.68% | **6.99%** | 6.62% | 6.62% | 11.76% | 23.53% |
| New Python | 6.82% | 6.25% | 6.82% | 6.82% | 6.82% | 15.91% |

* Rates average over the registered draws and
  include refusals. The new stack index result
  varied from 5.88% to 7.35%. The programs
  using more than one state contributed 2.21
  points. Other gains came from different
  learned operation prices in a larger course.
  On new Python the students never recovered a
  procedure using more than one state.
* On new stack, state induction succeeded for
  26.47%. Unavailable teacher answers ruled out
  30.88% during discovery. The index programs
  reproduced 7.72% of all procedures on the small
  alphabet. On 0.74% they then predicted an
  invalid state on a larger input. Every offered
  program passed through length 64. There were
  no missing teacher answers for offers through
  32. At 64 the stack diagnostic lost 1.47
  points to teacher refusal. On earlier stack,
  index precision was 98.39%. On earlier Python
  it was 100.00%.
* **Keep simple state names.** Predicting future
  edits took 36.19% more search attempts on new
  stack and 53.99% more on new Python. The
  original indices required 416.18% more
  attempts than the one-state learner on new stack. State discovery and
  validation are extra. No speed claim.
* The [absolute sum followed by halving](traced-learning-changes-of-state.md)
  illustrates the gap. Search learned the
  parity switch on the first draw. It missed
  the rounded half of the new magnitude for
  both parities. A more useful property could be
  that adding two to the magnitude always adds
  one to both updates without changing the switch.
* Registration `9187f295`, `d28hp-frozen.json`,
  `d28hp-results.json`, `launch/d28hpmethod.py`
  and `launch/d28hpgrid.py`. 2026-12-29 Pacific.

## Before learning the updates as another sequence

Treat the columns of a transition table, ordered
by the input integer, as **another stream**.
As the integer increases, the next state can
cycle and the emitted value can change by a
repeating sequence of increments. Look for the
shortest cycle shared by the entire table.
There is no dependence on the names of states
and no search through the student's instruction
set.

* Use the frozen small machines above. For each
  step, jointly predict the changes in every
  emission and the destination states on arrival.
  Include the first answer in the same way.
  Require at least two complete cycles. Try the
  full signed range, or grow out from zero
  separately in each direction allowing an
  initial transient on each side. For a tie in
  transient plus period, prefer a shorter period.
  Also try the full range first with the two
  sides as fallback.
* Compare with a single state and with repeating
  absolute rows. No other recovery if a fit
  fails. Freeze and score as above including
  every pair, fresh streams to 32 and stress
  to 64. Report the precision price if we allow
  just one step of repetition beyond the first
  cycle. Check agreement across the practice
  draws. Predict the combined rule will add at
  least 5 points to index synthesis with 95%
  precision on new stack. Look for transfer to
  new Python as well. Do not call this a faster
  replacement until timing it.
* Prefix `d28hq`, reuse seed 625917, no new
  dev or test questions. 2026-12-29 Pacific.
