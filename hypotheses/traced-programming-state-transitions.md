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

## Learning a cycle in how the updates change

![Cycles fill in updates on new integers](../reports/learning-value-20261221/cycles-in-the-updates.png)

**Try a single cycle first, then learn each
side of zero separately.** On new stack this
recovers 20.59% against 6.99% for program
search, an extra 13.60 points. On new Python
it reaches 15.91%, matching the diagnostic
that saw the large inputs. Each acceptance
decision and grade agreed across the practice
draws. States may still have different names.
Every accepted correct program also passed
the stress panel through 64. There were no
unavailable teacher answers on offers.

| Ordered columns | New stack | New Python | Earlier stack | Earlier Python |
|---|---:|---:|---:|---:|
| Changes with one state | 11.76% | 6.82% | 20.16% | 17.46% |
| Repeat absolute rows | 11.76% | 13.64% | 16.13% | 23.02% |
| Repeat changes across zero | 11.76% | 9.09% | 19.35% | 30.16% |
| Separate sides | 17.65% | 13.64% | 26.61% | 30.16% |
| Across first, then separate | **20.59%** | **15.91%** | **26.61%** | **30.16%** |
| Relax the evidence | 17.65% | 15.91% | 23.39% | 30.16% |

* The columns for the rounded half of the sum
  of absolute values repeat every two steps,
  with a gain of one per cycle. The parity
  of half the signed sum takes a cycle of four
  steps with zero net change. The same learner
  recovers both rules. Comparing state names
  only for equality removes the burden of
  generating the particular integers previously
  assigned to them.
* Precision of the combined rule was 100.00%
  except on earlier Python, at 95.00%. The
  exceptions use the bit length of a list
  minimum. The last few sizes in training
  stay on a plateau. The machine predicts
  that this will continue indefinitely.
* Requiring only one extra matching step
  reduced stack precision to 80.00% on new and
  67.44% on earlier procedures. An apparent
  cycle across zero can also preempt a correct
  split. Keep the stronger check.
* Registration `d2ce391e`, `launch/d28hqseq.py`,
  `launch/d28hqgrid.py`, `d28hq-frozen.json`
  and `d28hq-results.json`. Small state fits
  come from `d28hp-frozen.json`. These are
  tests of procedures induced from training
  search. No original PBE score or timing
  claim. 2026-12-29 Pacific.

## Before charging for how late a cycle begins

On a branch with an initial transient, charge
the transient to the evidence required of a
cycle. The complete rule first explains a
prefix of length transient plus period. Ask
it to predict at least that many unused steps
correctly. This leaves the across-zero model
unchanged. Compare this with requiring no
transient and with the previous learner. Use
only the same small tables for all choices.

* Freeze and verify agreement with the prior
  complete panel on retained fits. Check fresh
  repeated, alternating and random streams
  through 32 at larger magnitudes up to 1024,
  both signs of powers of two and their immediate
  neighbors, and all pairs of those boundary
  values. Report teacher refusals separately.
  Check whether different labelings produced
  behaviorally identical expanded machines by
  a joint traversal including every symbol up
  to magnitude 1024.
* Predict the longer confirmation fixes the
  known bit-length errors while losing at most
  1 point on each new domain and keeping 95%
  precision. The old mistakes informed this
  choice. For a negative control, include a
  simple threshold just above the original
  range. No fit on −6 through 6 can prove
  there is no such threshold. Check whether
  the identified cycle formulas for both
  half-sum procedures hold by induction.
* Prefix `d28hr`. Seed 625917, fresh offset
  20000. No dev or test. 2026-12-29 Pacific.

## Longer confirmation loses correct programs

![Coverage and agreement with a wider teacher](../reports/learning-value-20261221/checking-a-late-cycle.png)

Requiring as much confirmation as the length of
the initial rule removed the bit-length errors
but **lost 2.94 points on new stack**. This
exceeds the registered allowance. Starting the
cycle immediately cost more in both new domains.
Keep the original rule with independent checks.

| Verified through both panels | Original | Longer confirmation | No transient |
|---|---:|---:|---:|
| New stack | 20.59% | 17.65% | 14.71% |
| New Python | 15.91% | 15.91% | 9.09% |
| Earlier stack | 25.81% | 25.00% | 22.58% |
| Earlier Python | 30.16% | 30.16% | 30.16% |

* Up to magnitude 1024 the original offers on
  both new inventories have **100.00%** verified
  precision. In earlier stack, a teacher refused
  on input 129 and elsewhere. This left 0.81%
  unverified in each arm with no observed wrong
  answers there. In earlier Python, precision
  went from 95.00% to 100.00% under either
  restriction.
* A stronger check compares the machines from
  different practice orders at **every reachable
  pair of states** on the expanded alphabet,
  including initial outputs. Agreement there
  implies identical answers at every length.
  It failed only for the bit-length errors.
  Even the small pair (−1, 0) separates the
  fits. Training order can reveal a mistake,
  but shared mistakes remain possible. A
  synthetic function counting inputs above 6
  is indistinguishable from zero on all the
  small lessons and fooled the stricter learner.
* For the half-sum rules, the cycle also proves
  generalization for the corresponding arithmetic
  functions. The absolute-value rule repeats
  the destinations every two steps on each
  side and adds one to each emission. The signed
  rule for parity repeats every four and adds
  zero. We checked each residue and reachable
  state against the running sum modulo two or
  four, including initialization. Translating by
  a period preserves these identities. Induction
  on the input length gives equality for arbitrary
  mathematical integers. This says nothing about
  interpreter resource limits.
* The first harness assumed equivalence across
  practice orders and stopped. The retry kept
  the frozen fits and recorded disagreement.
  Registration `d06d4bdd`, `d28hr.log`,
  `d28hr-frozen.json`, `d28hr-results.json`,
  `d28hr-witness.json`, `launch/d28hrrules.py`,
  `launch/d28hrgrid.py`, `launch/d28hrfix.py`
  and `launch/d28hrtrace.py`. 2026-12-29 Pacific.

## Before exposing integer extension

Try a smaller implementation that jumps to
the same position in a cycle and adds the net
change times the number of periods. Keep the
small machine intact and extend it to requested
integers with no teacher calls. Require the
original complete evidence rule, preserving
negative jumps, transient steps and arbitrary
state names. Check either sign of very large
inputs, refusal on irregular data and known
limits. Require identical acceptance decisions
and tables across all frozen small machines
and draws on −50 through 50 and −1024 through
1024. No timing, dev or test claim. Prefix
`d28hs`. 2026-12-29 Pacific.

## Direct jumps reproduce the learned cycles

[Run the example](../docs/GUIDE.md#extend-the-machine-to-new-integers).
The [integer extension](../experiments/traced_fragments/integer_cycles.py)
matched **100.00%** of the decisions and
expanded tables at both ranges, including
negative jumps. It materializes only requested
new columns and keeps the old machine intact.
The [tests](../tests/test_traced_integer_cycles.py)
also cover a hidden threshold and jumps past
the range of machine integers.

The first harness assumed every procedure
yielding a small machine did so under every
practice order. A refusal contradicted that
assumption. The retry verified the exact set
of fits from each order. Registration
`c21090ad`, `d28hs.log`, `launch/d28hsgrid.py`,
`launch/d28hsreplay.py`, `d28hs-results.json`.
2026-12-29 Pacific.
