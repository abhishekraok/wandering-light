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

## Changing the state recovers more programs

![Identifying finite states from changes](../reports/learning-value-20261221/remembering-the-change.png)

**The extra state helps across domains.** On
newer stack programs a single update per symbol
recovered 16.00%. Allowing a learned state
raised coverage to 23.20%. Every additional
program used a state that could vary with the
earlier history even for a fixed last item.
Learning the state missed 4.00% of the population
recovered by the full last-item table and gained
7.20% beyond it. The tables are complementary.

| New programs | One state | Last input | Learned state | Extra beyond both | Questions vs last | Symbols vs last |
|---|---:|---:|---:|---:|---:|---:|
| Stack | 16.00% | 20.00% | 23.20% | 7.20% | 14.19% | 49.92% |
| Python numbers | 5.00% | 5.00% | 11.67% | 6.67% | 23.45% | 64.80% |
| Python text | 5.56% | 8.33% | 13.89% | 8.33% | 30.99% | 84.96% |

One stack program divides the sum of absolute
values by two, rounding down. Starting from 0
or 1 gives the same answer. Adding 1 distinguishes
them. The learner found two states by asking
about appending −13. A numeric Python program
halves a sum and takes its parity. The learner
found four states. This is an interpretation
after freezing the fits. The learner saw answers
alone. A state varying at fixed last item is a
property of the machine, not a minimality claim.

* All installations made by learning **changes**
  passed all pairs and fresh prefix checks through
  32. Including lengths through 64 left 89.66%
  precision on newer stack programs and 97.44%
  on earlier ones. Every new failure was a
  missing teacher answer. Both Python groups
  kept 100.00% on both inventories. Simple
  absolute states helped most on tasks with
  few possible outputs. Controlled tests
  included periodic and delayed effects and
  random machines emitting strings.
* One training draw. For discovery, use short
  pairs and every prefix of random, repeated
  and alternating streams to 32. Use the same
  finite checks for all methods. Question
  budgets count distinct inputs per direction.
  The table reports their union, including
  failed attempts. Synthetic inputs and
  filtered inventories. Does not measure
  solve rate or time saved.
* Registration `0295119a`, `d28hi-frozen.json`,
  `d28hi-results.json`, `d28hitoy.log`,
  `launch/d28himachine.py`, `launch/d28hitoy.py`,
  `launch/d28higrid.py`. 2026-12-29 Pacific.

## Before locating counterexamples only when needed

Checking all prefixes made short queries common
and long ones costly. Try **asking for only the
endpoint** of each long test. If it fails, obtain
the prefixes needed to find the first failure.
A teacher with a short-lived error might now slip
through. Also check whether the state has the
claimed interpretation in the two examples above.

* Use the newer inventories, previous alphabets,
  state bound and observations. Keep the initial
  draw and make three new seeded draws. Compare
  full validation for learning changes to checking
  just the endpoint at length 32, and checking
  at varied lengths from 2 to 32. Keep the short
  pairs and the transition queries. Use the same
  test streams in all arms and include direct
  questions in the cost of finding a failed
  prefix. Compare with one state for the varied
  rule. Pay all distinct queries including failures.
* Replay the original draw. Freeze before all
  pairs, new random, constant and alternating
  streams through 32 and 64, and all triples
  with a repeated symbol in any position through
  the same alphabets. Require perfect precision
  on each draw through 32 including the triples.
  Check every transition of the two identified
  examples against an independent arithmetic
  specification by exploring the finite product
  of learned and expected states. Fail on a
  difference, including disagreement between
  an assumed rounding rule and a teacher query.
* Predict at least 50% fewer symbols on stack and
  at least 95% of full confirmed coverage there
  for varied lengths with perfect precision.
  Take the cheapest qualifying approach to live
  timing per domain. Include the full method if
  it alone passes. Prefer the simpler rule at
  length 32 within 5% of the cheapest. Require
  at least 2 points beyond one state on average
  in that domain. No dev or test. Prefix
  `d28hj`, 2026-12-29 Pacific.

## A short test exposes a wrong text machine

![Learning from sparse checks](../reports/learning-value-20261221/varying-the-length-of-a-test.png)

**Use varied lengths on stack and Python
numbers for timing.** Testing the endpoints
of sequences of varied lengths preserved every
confirmed machine from checking all prefixes.
On stack it saved 57.36% of questions and
86.38% of symbols, on numbers 33.07% and
63.86%. All installations in these domains
passed through length 32. Holding the length
at 32 missed functions with failures in
between. On numbers its worst precision fell
to 53.85%. Some counted set bits in the length.

**On text even the earlier full check missed
a distinction.** A procedure reverses the order
of words and returns the length. The input
`"  a"` with two leading spaces exposed a
mistake on every draw. With repeated symbols
in triples included, confirmed coverage on
newer text fell from 13.89% to 11.11% and
precision to 80.00%. Hold off on text.
This extends the preceding audit, which used
all ordered pairs and fresh strings. It also
shows why varied lengths alone cannot certify
a replacement.

The learned state has an exact interpretation
in the two earlier examples. Independently
compare every starting answer and explore
every reachable pair of learned state and
remainder. Check that their changes agree on
every next input in the alphabet. For the
absolute sum the states matched parity. For
the Python sum they matched the residue modulo
four. In both cases the change is invariant
to adding a multiple of that modulus to the
previous total. This proves the learned updates
implement these arithmetic rules on the whole
alphabet, assuming unbounded arithmetic.
Agreement with the teacher was checked on the
paid queries. A resource-limited implementation
can refuse long sequences.

All fits replayed on the first draw. Checks
through 64 still give 89.66% stack precision
and 100.00% on numbers for varied lengths.
The three additional draws reuse the procedures.
Registration `1f914edb`, `d28hj-frozen.json`,
`d28hj-results.json`, `launch/d28hjmethod.py`
and `launch/d28hjgrid.py`. 2026-12-29 Pacific.

## Before paying for the learned state

Can new states earn their discovery cost? Use
the [shared-input bank](traced-testing-replacements.md#shared-inputs-narrow-the-gain)
on the new stack inventory and the batched
Python interface on the new numeric inventory.
Return an answer or refusal **after every item**.
Use the earlier workload sizes and width 16,
the same alphabets, fresh streams with new
seeds and four rotated orders in separate
workers. No code or original grades in learning.

* Compare direct execution, the [simple
  catalogue](traced-testing-replacements.md#the-saving-transfers-when-every-prefix-matters),
  one state and learning states with the varied
  lengths above. Check each model against its
  frozen decision. Preserve all outputs including
  missing answers. Bill every discovery, validation,
  rejected attempt, fallback, input conversion and
  returned value. Warm the interface and exclude
  startup, caller creation of the streams and the
  independent output checks. Keep the direct bank
  for every unreplaced stack procedure.
* Contrast one batch with the complete workload.
  Measure both clocks after learning as well.
  Expect faster use for the learned state than
  a single state on stack. Require exact agreement,
  5% lower total median CPU and elapsed than
  direct and improvement on each rotation to
  claim savings. Require lower medians than
  both other learners for a recommendation.
  If discovery costs too much, estimate the
  reuse needed from observed costs. No dev or
  test. Prefix `d28hk`. 2026-12-29 Pacific.
