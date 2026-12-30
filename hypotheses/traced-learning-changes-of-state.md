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

## Learning the state costs most of what it saves

![State discovery and service together](../reports/learning-value-20261221/repaying-state-discovery.png)

**Use the simple catalogue on these repeated
prefix workloads.** All outputs and refusals
matched. All machines reproduced their frozen
decisions. The state learner on stack reduced
CPU in service by 14.63% but saved only 2.65%
CPU and 2.99% elapsed overall. It cost less than
direct execution in every order and still missed
the 5% target.

| New programs, full bill | Stack CPU saved | Elapsed saved | Python numbers CPU saved | Elapsed saved |
|---|---:|---:|---:|---:|
| Simple catalogue | 9.41% | 9.47% | 5.76% | 5.76% |
| Only one state | 5.99% | 6.08% | −2.24% | −2.18% |
| Learn states | 2.65% | 2.99% | −44.20% | −44.21% |

The short job (12.50% of the requests) favored
direct execution. State learning increased CPU
by 80.95% on stack and 390.44% on numbers.
On the full stack job discovery used 11.99% of
direct CPU. Holding median rates constant, the
point where learning the state would repay its
additional CPU relative to the catalogue is
366.62% of the full workload. Elapsed suggests
335.02%. These are projections from separate
medians. On numbers the catalogue was faster
even after discovery.

The stack bank shared input conversion for
direct calls and fallbacks. The catalogue also
shared the first questions across teachers.
The state learner queried teachers individually.
The measured advantage in service is for
execution after synthesis. It does not imply
the same gain inside search. Registration
`35a5a58d`, `d28hk-results.json`,
`d28hk-rent.json`, `launch/d28hkgrid.py`,
`launch/d28hkcell.py`, `launch/d28hksumm.py`
and `launch/lmpbatch.py`. 2026-12-29 Pacific.

## Before looking for a small certificate to stop learning

**Can the learner establish that its state budget
is too small, before trying to build a machine?**
If two histories cause different edits for the
same continuation, they cannot be represented
by the same state in this model. This holds for
numbers by addition. For strings, applying an
edit removes a fixed suffix and appends a fixed
ending. In a sequence of edits, additions that
cancel later removals are independent of the
initial string. Removing any residual common
prefix of the deleted and inserted suffixes
therefore gives the same reduced edit on every
valid starting string in a state. Test the other
end separately. This applies only to fixed edits
with an exact removal check. A rule that can
branch on the answer has no such restriction.

* Keep the newer stack and numeric inventories,
  draws and varied checks. Reject a direction
  early only for a missing response or an explicit
  witness of more than eight states. For the first
  test use the first 12 symbols as singleton
  histories plus nonempty prefixes of a random
  word through 12. Use a random single symbol
  and a short word as suffixes. Compare trying
  to learn on only those 12 symbols, with small
  random tests of varied length. Stop that trial
  once it has proved the bound or the small
  task fits. If inconclusive, use the same
  ordinary discovery. Reuse paid answers and
  check the final decision on all observations.
* Reconstruct the witnesses by comparing the
  responses independently. Record the share of
  rejected procedures that yield a certificate,
  the share of total input symbols saved and
  the result on every earlier installation.
  Check a controlled long-period counter and
  compare to programs that have many answers
  with only one state. Do not count failure
  to find a proof as evidence of learnability.
* I predict the small adaptive trial saves 30%
  of queried symbols on numbers and less on
  stack. Time a variant that keeps the exact
  learned machines, adds none and saves at
  least 25% of symbols on a domain. Prefer
  the simpler table within 5% of the best.
  Include both successful and abandoned
  screens in costs. No dev or test. Prefix
  `d28hl`. 2026-12-29 Pacific.

## The smaller problem can certify that learning will fail

![State limits and discovery work](../reports/learning-value-20261221/learning-when-to-stop-discovery.png)

**Try learning first on a small alphabet.** This
saved 54.49% of queried symbols on stack and
67.75% on Python numbers. Every decision and
learned machine stayed unchanged. Even when
only the proof matters, learning by following
a wrong prediction helped. The fixed table
saved 18.96% and 27.31% respectively.

| Among rejected procedures | Proof of excess states | Stopped early | Queries saved over all procedures |
|---|---:|---:|---:|
| Stack fixed probes | 50.78% | 70.57% | 26.29% |
| Stack adaptive | 56.77% | 93.75% | 53.16% |
| Numbers fixed probes | 61.32% | 61.32% | 27.45% |
| Numbers adaptive | 90.09% | 90.09% | 64.06% |

Early stops also include a missing response.
For a proof require different edits on shared
continuations for more histories than the
state budget admits, in every direction tested.
Independently re-queried and verified all such
witnesses. The adaptive learner recognized the
controlled counter exceeding the limit without
rejecting simple accumulation. Inconclusive
checks fell back to ordinary discovery. Means
over the same draws. No timing inference yet.
Registration `23f05445`, `d28hl-frozen.json`,
`d28hl-results.json`, `launch/d28hlcert.py`
and `launch/d28hlgrid.py`. 2026-12-29 Pacific.

## Before timing an early proof

Time learning with the adaptive certificate,
the fixed grid and the previous full method
on new stack and numeric procedures. Reuse
the same setup as the [prefix job](#learning-the-state-costs-most-of-what-it-saves),
including bank construction on stack. Time
all queries, unproductive screens, validation,
installation and refusals. Verify the exact
final program tables and positions in the bank
against each earlier timed cell. Keep the
original independent acquisition function for
the baseline. Alternate orders, one fresh
worker per cell, two cycles of the same four
draws. Check proof witnesses outside timing.

Since execution does not change, substitute
each setup cost into the **same** measured
execution per draw and report this explicitly
as a projection. Expect at least 20% lower
median CPU and elapsed for discovery on both
systems. Require that and faster discovery
on every draw in both cycles to claim savings.
Before a new live service comparison require
projected savings of 5% on both clocks and
a smaller cost than the catalogue on that
domain. No dev or test. Prefix `d28hm`.
2026-12-29 Pacific.

## A small alphabet halves discovery time

![Paying for the early proof](../reports/learning-value-20261221/state-budget-proofs.png)

**Discovery was faster in every comparison.**
Trying the small alphabet saved 49.27% CPU
and 49.26% elapsed on stack. On Python numbers
it saved 56.15% on both. Even the smallest
saving was 46.96% across draws, cycles,
domains and clocks. The fixed table saved
23.36% CPU and elapsed on stack, 27.88% CPU
and 27.87% elapsed on numbers.

The same machines and fallback choices let us
combine those setup times with the **previous**
service timings. This projects 8.64% CPU and
8.97% elapsed saved versus direct on stack,
still 0.85% and 0.56% more expensive than the
simple catalogue. On numbers it projects 13.43%
more CPU and 13.45% more elapsed than direct.
Keep the catalogue for the full workload.
The combined figures are estimates. We did not
time those combinations as complete jobs.

Included the small trial on every program,
including all unsuccessful checks. Reverified
the proofs outside timing. Registration
`ea71386e`, `d28hm-results.json`,
`launch/d28hmgrid.py`, `launch/d28hmcell.py`
and earlier `d28hk-results.json`.
2026-12-29 Pacific.

## Before asking a state question after a repeated input

A [wrong text machine](#a-short-test-exposes-a-wrong-text-machine)
survived all pairs and full random prefix tests.
Two spaces followed by a letter broke it. Does
the machine have a way of discovering what it
still needs to ask? [Chow's method for testing
finite machines](https://doi.org/10.1109/TSE.1978.231496)
motivates applying distinguishing sequences
after reaching a state. Try a restricted version.
We have no bound on the teacher's states.

* Begin with the varied checks and original
  state learner. After a successful fit, ask
  each symbol twice followed by each suffix
  the learner needed to distinguish states.
  Ask about the repeated pair alone too. Give
  every failure back to the learner, including
  all previous observations. Repeat with any
  new tests until stable, under the same total
  state and question limits. Charge the union
  of all queries, including failures.
* Compare just the pairs, exchanging the
  second symbols by random permutation and
  replacing suffixes with random words of
  the same lengths. Also test replacing the
  second **and** the suffix. Keep the same
  symbol coverage. A probe suggested by the
  learner can prove useful even when a random
  suffix would have been just as good. Require
  evidence against each control to credit
  each component separately.
* Run all previous draws on the newer text
  programs. Also use the earlier text inventory
  to test for other failures. Keep all proposals
  frozen before checking every pair, every
  triple with a repetition and fresh random,
  repeated and alternating prefixes up to
  32, then 64. Record both wrong answers
  and teacher refusals. Compare to the
  original varied check on every draw.
  Independently verify any new solution
  for normalized text length against a
  finite specification on the whole alphabet.
* Expect a repair for the known case on all
  draws. Call this broader evidence only
  with gains on other procedures and
  perfect precision through 32. Also check
  synthetic hidden switches that require
  a particular symbol twice or different
  symbols in sequence, with effects observable
  only after a later input. A miss here would
  bound the class of faults this can diagnose.
  No dev or test. Prefix `d28hn`.
  2026-12-29 Pacific.

## A test after repetition reveals the missing state

![Checking a repeated input before a continuation](../reports/learning-value-20261221/checking-a-state-after-repetition.png)

**The learner repaired the text procedure on
every draw.** Repeating the symbol and then
asking its own distinguishing question was
enough. The added state separates leading
whitespace from space after a word. Append a
letter after leading spaces and length grows
by one. After a completed word and a space,
the same letter adds two. Verified every
transition on the finite alphabet against the
rule for measuring the text after normalizing
whitespace. Reversing the word order leaves
that length unchanged.

* New text coverage rose from 11.11% to
  13.89% with 1.59% more queries. Precision
  reached 100.00% on every draw through 64.
  Repeating the symbol alone left 80.00%
  precision. Replacing the second symbol with
  a different one lost the repair. Keeping
  repetition but using random suffixes repaired
  it in 75.00% of draws. Testing the known
  failure provides little evidence for which
  suffix will be best elsewhere.
* Earlier text programs also improved. Mean
  coverage rose from 51.95% to 52.68% and
  worst precision from 96.36% to 100.00%.
  Repeated pairs alone matched this result.
  The additional recoveries involved detecting
  a space. Some prior installations counting
  a specific letter were rejected. Credit
  repetition for the broader result.
* A synthetic switch activated by repeated
  symbols was detected but the learner declined
  under the query allowance. In a diagnostic
  with the limit relaxed, recovery used 52.84%
  of the full singleton and pair table, over
  the 50% limit. A switch requiring a particular
  **different** second symbol still fooled the
  learner even with the relaxed budget. Keep
  independent checks.
* Registration `b87d98ec`, `d28hn-frozen.json`,
  `d28hn-results.json`, `d28hn-diagnosis.json`,
  `launch/d28hnmethod.py`, `launch/d28hngrid.py`
  and `launch/d28hndiag.py`. 2026-12-29 Pacific.

## Before making the state learner reusable

Provide a standalone Python learner for exact
integers and sequence edits. Keep arbitrary
hashable inputs, a teacher answering batches
of nonempty sequences, explicit finite tests
and an optional repeated-input check. Expose
one step as well as all prefix predictions.
A table cannot handle an unknown symbol or
a requested deletion that does not apply.
Test those cases, missing answers, limits,
both directions, controlled counters and
edits that depend on hidden history.

Replay all newer stack and numeric teachers
from the varied-length comparison, and both
text inventories with the extra repeated-input
check. Recreate all draws independently.
Require identical starting answers, states and
edits for every installation, the same refusals,
and no additional queries. Recheck the product
proofs. Keep the early cost screen separate if
it would complicate the learner. No timing claim,
dev or test. Prefix `d28ho`. 2026-12-29 Pacific.

## The public learner reproduces the machines

[Run the example](../docs/GUIDE.md#learn-a-state-from-changes-in-an-answer).
The [Python implementation](../experiments/traced_fragments/edit_state.py)
reproduced **100.00%** of the decisions,
questions and tables on all draws. It learned
on newer stack and Python numeric programs
with varied checks. Both text inventories
also used a repeated symbol before each
distinguishing suffix. Coverage on newer
programs remained 23.20%, 11.67% and 13.89%
respectively. Repeated the arithmetic and
text specification checks. No time or
generality claim for the new interface.

The public learner leaves out the preliminary
cost screen. Its limits apply to each direction.
[Tests](../tests/test_traced_edit_state.py)
cover delayed effects, observation reuse across
directions, unknown symbols, missing responses,
budget limits and failed deletions. Registration
`5bb03d75`, `d28ho-results.json`,
`launch/d28hogrid.py`. 2026-12-29 Pacific.

## Before calling only some prefixes

The [larger gain in service](#learning-the-state-costs-most-of-what-it-saves)
assumed an answer after every symbol. A caller
can skip intermediate answers or share them
between streams. How often must the caller
ask for learning the update to pay?

* Use the same newer stack and Python numeric
  inventories. Keep width 16 and the full
  workload. Use fresh sequences on the same
  alphabet. Request an answer at every step,
  every second, every fourth, or only at the
  end. Also test every fourth with groups of
  streams sharing their first half, to check
  whether exact caching is already enough.
  Return original values or refusals in order.
* Compare direct execution with a shared
  cache keyed by the whole requested prefix.
  Batch misses through the same native stack
  bank or Python interface. Retain cached
  answers across the workload. Also try the
  [simple catalogue](traced-testing-replacements.md#shared-inputs-narrow-the-gain)
  and the [state learner with a small preliminary alphabet](#a-small-alphabet-halves-discovery-time)
  in front of that cache. For each learned
  procedure run the update only through
  requested histories and retain the requested
  outputs. Use the same cache for fallback
  programs and the same lookup for learned
  answers. The state must still process skipped
  symbols. Reproduce the frozen models. Include
  the cost of finding no replacement.
* Time fresh processes, warm interfaces, rotate
  methods over the same draws. Bill discovery,
  teacher queries, conversion, calls, cache
  handling, fallback and reconstruction. Exclude
  process startup, caller generation and independent
  checks. Keep CPU and elapsed from each order,
  including the first batch separately. Check
  every output, including missing values, against
  direct. Compare requests returned from cache.
* Expect the catalogue to save at least 5% of
  CPU and elapsed versus direct and cache on
  stack with every answer and less than 5% with
  every fourth. Expect no state learner saving
  at every fourth on numbers. Require exact
  agreement, 5% savings on both medians and
  lower cost in each order for a recommendation
  over both controls. These are service costs
  on learned programs. No solve-rate, dev or
  test claim. Prefix `d28nk`. 2026-12-30 Pacific.

## Skipping answers changes when learning pays

![CPU savings when requesting fewer incremental answers](../reports/learning-value-20261221/when-the-caller-skips-answers.png)

**Use the simple catalogue for dense stack
requests. Use the cache alone when histories
share a start.** At every step on stack, learning
a simple update saved 6.01% CPU and 6.68%
elapsed over direct execution, and 10.61%
and 10.73% over exact caching. It won in every
order. No learner met the 5% threshold on
sparser requests or Python numbers. All answers
and refusals matched direct execution.

| Answer requested | Cache hits | Cache alone | Simple updates with cache | Learned states with cache |
|---|---:|---:|---:|---:|
| Stack, every step | 5.17% | −5.14% / −4.54% | +6.01% / +6.68% | +3.98% / +4.63% |
| Every second | 0.28% | −6.32% / −6.34% | +1.61% / +1.53% | −3.70% / −3.75% |
| Every fourth | 0.00% | +2.45% / +2.49% | −3.22% / −3.10% | −13.95% / −13.87% |
| Final only | 0.00% | −7.34% / −7.35% | −18.90% / −18.86% | −59.38% / −59.43% |
| Every fourth, shared start | 43.75% | +22.71% / +22.60% | +20.26% / +20.04% | +7.83% / +7.83% |
| Python numbers, every step | 5.18% | −7.53% / −7.62% | −8.53% / −8.54% | −31.13% / −31.16% |
| Every second | 0.32% | −4.69% / −4.66% | −5.02% / −4.92% | −51.10% / −50.90% |
| Every fourth | 0.00% | −1.68% / −1.68% | −19.25% / −19.28% | −86.94% / −86.96% |
| Final only | 0.00% | −4.02% / −4.04% | −57.35% / −57.37% | −261.72% / −266.23% |
| Every fourth, shared start | 43.75% | +30.15% / +30.16% | +12.79% / +12.80% | −63.82% / −63.81% |

* Pairs are median total CPU and elapsed
  **savings** relative to direct execution.
  Negative means extra work. Cache hits are
  exact repeats of requested prefixes. For
  shared starts the cache saved at least
  20.46% CPU and 20.51% elapsed on stack
  and 14.58% CPU and 12.91% elapsed on
  numbers in each order. For unrelated
  streams at every fourth step the stack
  cache had no hits and lost as much as
  14.23% CPU in one order. Treat the small
  median advantage there as timing noise.
* Discovery matters even on dense requests.
  On the first batch alone the stack catalogue
  cost 8.20% more CPU and 6.49% more elapsed
  than direct execution. On numbers the
  previous [catalogue without this cache](#learning-the-state-costs-most-of-what-it-saves)
  had saved time over a full dense job. Streams
  and timing runs differ. No direct comparison
  against dropping the cache on learned calls.
* Timed fresh workers on a separate core with
  warm interfaces. Included the small-alphabet
  screen, other discovery, teacher calls, cache,
  input sharing, fallback and returned results.
  Compared per-program output digests including
  refusals with direct execution, checked the
  selected models and verified the preliminary
  proofs outside timing. Service only. No
  search score, dev or locked test.
* Registered in `328815fa`. See
  `checkpoints/learning-value-20261221/` for
  `d28nk-results.json`, `d28nk.log`,
  `d28er-inventory.json`, `launch/d28nkgrid.py`,
  `launch/d28nkcell.py`, `launch/d28hkcell.py`,
  `launch/d28hmcell.py` and `launch/d28hlcert.py`.
  2026-12-30 Pacific.

## Before choosing how to execute a changing workload

The [previous comparison](#skipping-answers-changes-when-learning-pays)
gave each method a stable workload. Can a
caller without a forecast get the benefit
of both repeated histories and frequent
updates?

* Serve the same stack and numeric Python
  inventories on fresh sequences with seed
  68133514. Serve successive blocks of dense
  histories, final answers only and shared
  starts sampled at every fourth step. Use
  the previous block sizes, alphabet and
  width. Reverse the order of the blocks
  across draws. Keep the order within each
  request. The solver sees one batch at a
  time, including which prefixes are needed.
* Compare direct execution, a cache across
  batches, the simple catalogue without a
  cache and both together. Add a caller
  that caches only when at least 20% of
  requested prefixes in this batch repeat.
  On the other batches that need all answers,
  learn only after a previous such batch,
  then apply the learned updates. Use direct
  execution for the rest. Compare that rule
  with never learning and with learning on
  the first dense batch. Same decisions on
  either machine, no program names or grades.
* Pay for decisions, new models, fallbacks,
  cache, conversion and answers, including
  discovery that buys nothing. Time in fresh
  processes with the previous warm interfaces.
  Rotate methods over the same draws. Check
  per-program outputs and refusals against
  direct and compare fitted models to the
  previous catalogue. Report the first batch
  and the whole job. Show costs at each
  frequency including any learning it caused.
* Expect waiting to save at least 5% CPU
  and elapsed versus direct on each machine
  and beat every fixed strategy on stack.
  Attribute a gain to learning only when
  ahead of the same cache rule without
  learning on both medians and in every
  order with 100% agreement. Report if
  immediate learning does better. No dev,
  locked test or solve-rate claim. Prefix
  `d28np`. 2026-12-30 Pacific.

## The changing workload needs closer timing pairs

![Timing a changing workload](../reports/learning-value-20261221/switching-how-to-answer.png)

**No reliable win for learning over choosing
when to cache.** Waiting until a dense batch
repeats saved 9.64% CPU and 9.62% elapsed
on stack and 12.18% and 12.18% on Python
versus direct. Compared to the same rule
without learning, the differences were
+2.36% and +2.37% on stack, −0.61% and
−0.47% on Python. The worst paired order
cost 8.71% more CPU and 8.66% more elapsed
on stack and 20.72% and 20.74% more on
Python.

| Wait for demand vs direct | All | First batch | Every step | Final only | Shared starts |
|---|---:|---:|---:|---:|---:|
| Stack | 9.64% / 9.62% | 7.69% / 7.41% | 7.69% / 7.63% | 1.50% / 1.57% | 19.24% / 19.42% |
| Python numbers | 12.18% / 12.18% | 7.28% / 7.21% | 9.87% / 9.88% | 8.32% / 8.33% | 24.02% / 24.02% |

* Each pair gives CPU and elapsed savings
  comparing medians over rotated orders.
  Fixed learning with caching saved 18.50%
  and 18.43% on stack. Immediate learning
  with the cache rule saved 19.36% and
  19.34%. On Python they saved 6.31%
  and 6.23%, and 5.24% and 5.23%.
  First batches alternate between every
  step and shared starts. Initial setup
  is charged to the first batch. Later
  learning is billed when requested.
* Even on dense Python requests, the cache
  rule **without learning or using a cache**
  saved an apparent 11.85% CPU and 11.73%
  elapsed. It ran the same direct path plus
  a check for repeats. Whole jobs ran in
  turn. This much variability makes it hard
  to credit small gains to the decision rule.
  Matched every output, refusal, routing
  choice and fitted model to the controls
  or independent checks. No solve-rate,
  dev or locked test.
* Registration `9de94bfc`. See
  `checkpoints/learning-value-20261221/` for
  `d28np-results.json`, `d28np.log`,
  `launch/d28npgrid.py`, `launch/d28npcell.py`,
  `launch/d28nkcell.py` and `launch/d28hkcell.py`.
  2026-12-30 Pacific.

## Before pairing service one batch at a time

Repeat [the changing workload](#the-changing-workload-needs-closer-timing-pairs)
on identical inputs. Use one process per
method with warm interfaces as before. Rotate
which process goes first at **every batch**.
All take turns on a single core. Pay the
same internal costs including discovery.
Keep conversion and reconstruction inside
the clocks, dispatch and independent checks
outside. Check every answer, refusal, timing
boundary and routing choice against the
original records.

Include a second independent copy of choosing
when to cache without learning. Treat the
absolute median cost difference between copies
as the noise floor per clock. Show the worst
paired order too. Keep the original criterion
and require more than this noise floor for any
claimed saving. Predict at least 5% lower CPU
and elapsed on stack relative to choosing when
to cache for immediate learning, with a smaller
gain on numbers. No solve-rate or benchmark
evaluation. Prefix `d28ns`. 2026-12-30 Pacific.

## Learning pays on top of a selective cache

![Matched timing with changing callers](../reports/learning-value-20261221/learning-with-changing-requests.png)

**Learning a simple update helped on both
machines.** When the cache rule would have
executed directly, start learning at the
first batch that needs every prefix. Compared
to choosing when to cache without learning,
this saved **5.05% CPU and 4.95% elapsed**
on stack, **5.49% and 5.51%** on Python.
The gain survived every order and both
copies of the control. The stack elapsed
saving fell just below the predicted 5%.

| Savings over direct execution | Stack CPU | Elapsed | Python numbers CPU | Elapsed |
|---|---:|---:|---:|---:|
| Cache always | 2.87% | 2.87% | 2.09% | 2.11% |
| Learn without caching | 9.96% | 10.01% | 6.64% | 6.59% |
| Learn and cache always | **11.98%** | **11.78%** | 7.29% | 7.27% |
| Choose when to cache | 4.14% | 4.24% | 4.66% | 4.63% |
| Repeat that control | 3.67% | 3.75% | 5.48% | 5.47% |
| Also learn after seeing demand | 7.83% | 7.81% | 8.14% | 8.21% |
| Also learn at first demand | 8.98% | 8.98% | **9.89%** | **9.88%** |

* Always combining learning and caching beat
  immediate selective learning on stack.
  The latter cost 3.41% more CPU and 3.18%
  more elapsed. On Python the latter saved
  2.81% and 2.82% in total, with at least
  1.21% savings on both clocks in every
  order. Immediate learning led waiting on
  medians but lost in some orders.
* Median differences between repeated cache
  rules were 0.49% CPU and 0.50% elapsed on
  stack, 0.85% and 0.88% on numbers. Immediate
  learning saved at least 2.85% and 2.46%
  across orders against either copy on stack
  and 2.25% and 2.23% on numbers. The first
  batch alone cost 0.45% and 0.51% more than
  direct on stack, 9.96% and 9.95% more on
  numbers. Service must last long enough.
* Compared to [the initial timing](#the-changing-workload-needs-closer-timing-pairs),
  the same dense Python path with an added
  repeat check went from apparently saving
  11.85% CPU to costing 1.90% more. Rotate
  at every batch for future service studies.
  The program inventories and requests are
  the same. All choices, models and outputs
  reproduced. Checked that clocks did not
  overlap. The terminal watcher ended before
  the service. The capped service finished
  and wrote all results. No search score,
  dev or locked test.
* Registration `fc554f86`. In
  `checkpoints/learning-value-20261221/` see
  `d28ns-results.json`, `d28ns.log`,
  `launch/d28nsgrid.py`, `launch/d28nscell.py`
  and `launch/d28npcell.py`. 2026-12-30 Pacific.

## Before learning directly from answers that were requested

[Changing demand](#learning-pays-on-top-of-a-selective-cache)
made the upfront cost of practice matter.
For an additive function the change from
one answer to the next teaches the contribution
of an item. This also works for concatenation
and for selectors. Can a user teach the update
simply by requesting intermediate answers?

* Keep the same programs found by search on
  stack and Python numbers. Draw independent
  dense requests as above, seed 68133515,
  four orders. For training use the first
  quarter of the initial batch or all of it.
  Charge full direct execution of those
  requests. Serve the rest, then seven fresh
  batches. Check separately on constant and
  alternating inputs of length 32, also
  requiring every prefix.
* Learn which item supplies an answer
  (largest, smallest, first, last) or how
  to add or concatenate its contribution at
  either end. Keep the first rule consistent
  with all observed answers. Reject refusals.
  On later requests ask the original function
  only for requested prefixes needed to
  recover missing contributions, including
  the preceding answer where necessary.
  Count every query and fall back on any
  contradiction. Compare with keeping only
  the singleton entries after fitting, and
  with active practice as above, including
  its separate probes. Test each output
  and refusal against direct execution.
* Expect full passive fitting to recover
  most of the active rules. For timing require
  exact answers on both ordinary and stress
  inputs, at least 90% of active coverage
  and at least 90% of its reduction in calls
  on both inventories. Prefer the earlier
  start if it passes. Calls need not predict
  time. Prefix `d28nw`. 2026-12-30 Pacific.

## Requested answers teach the rules but miss rare failures

![Learning from the answers a caller needs](../reports/learning-value-20261221/learning-from-requested-answers.png)

**Do not replace a stack program from
ordinary answers alone.** Both starts
recovered 100% of the programs that active
practice replaced. With the full initial
batch, 98.92% of replacements on stack were
exact throughout. A spurious first-item rule
survived. Starting earlier also accepted a
spurious minimum rule. Waiting removed some
errors but kept others even on ordinary inputs.

| Evidence | Stack calls saved | Exact rules | Python calls saved | Exact rules |
|---|---:|---:|---:|---:|
| Practice separately | 15.97% | 100% | 14.52% | 100% |
| First 25% of a batch | 18.20% | 96.91% | 16.02% | 100% |
| Whole initial batch | 16.26% | 98.92% | 14.53% | 100% |
| Whole batch, keep just singletons after fitting | 16.10% | 98.92% | 14.47% | 100% |

* Coverage after the whole batch reached
  18.60% of stack programs and 16.67% on
  numbers. On outputs assigned to an update,
  agreement was 99.9947% on ordinary stack
  requests, 100% on constant inputs and
  99.9653% on alternating inputs of twice
  the length. On numbers all answers agreed.
  Counted each order separately. Stress
  panels start from the same state after
  serving all ordinary requests.
* Consecutive answers can teach the value
  associated with a symbol even when the
  caller never asked about that symbol alone.
  Keeping those values cut the additional
  requests to fill gaps from 0.173% to 0.011%
  of ordinary calls on stack, 0.118% to 0.050%
  on numbers. Active practice used 2.43% and
  2.14% outside the workload. The early
  learner disabled 3.09% of its stack models
  on inconsistencies. This did not catch all
  false predictions. No timing or solve claim.
* Registration `90b33dba`. In
  `checkpoints/learning-value-20261221/` see
  `d28nw-results.json`, `d28nw.log`,
  `launch/d28nwgrid.py` and
  `launch/d28nwcore.py`. 2026-12-30 Pacific.

## Before challenging only the surviving proposals

After the first quarter of a dense batch,
most attempted replacements have already
failed. Spend deliberate checks only on
survivors. Does testing a symbol in more
than one position earn its cost?

* Use fresh requests with seed 68134615.
  Keep the inventories, schedule and stress
  tests from [passive fitting](#requested-answers-teach-the-rules-but-miss-rare-failures).
  Repeat the early passive and separate
  practice controls. For each proposed
  operator ask for missing singleton entries
  and check the existing entries against any
  new evidence. Contrast this with also
  checking each symbol next to its successor
  in a randomly shuffled cycle. Each symbol
  appears once in either position. Compare
  to the same number of random pairs and
  repeating each symbol. Disable failed
  proposals and use the original program.
  Count all setup, fallbacks and requests.
* Expect a cycle to catch the bad rules.
  For timing require complete agreement
  including stress and refusals, at least
  90% of active coverage and more calls
  saved than active practice on both
  inventories. Take singleton completion
  alone if sufficient. Challenge the
  survivor separately on exhaustive ordered
  pairs and longer repeated blocks before
  timing. Report misses. Prefix `d28nx`.
  2026-12-30 Pacific.

## Covering every position can miss a rare interaction

![How pair tests fail](../reports/learning-value-20261221/the-limits-of-pair-coverage.png)

**Do not time the cycle.** Checking each
item once in either position caught the false
first-item rule on fresh streams. It missed
a program that filters items into different
groups before concatenating them. Turning that
program into a map that concatenates individual
results can silently change the order.

| Early checks on stack proposals | Ordinary calls saved | Exact throughout service | Exact on every ordered pair |
|---|---:|---:|---:|
| Separate practice | 15.97% | 100% | 100% |
| Requests alone | 17.97% | 98.96% | — |
| Fill missing singletons | 18.17% | 97.87% | 97.87% |
| Also repeat each symbol | 17.94% | 97.87% | 97.87% |
| Also random pairs | 17.75% | 98.92% | 98.92% |
| Also pairs in a cycle | 17.75% | 98.92% | 98.92% |

* All methods recovered 100% of the actively
  learned programs. Without filling missing
  entries later, we lose a chance to catch
  an error. Requests alone triggered fallback
  on 3.13% of stack proposals. With singleton
  completion they never did. The pair tests
  cost the same, including early rejections.
  Discovery took 0.27% of a full direct stack
  workload with the cycle versus 2.43% with
  separate practice.
* Tested each complete rule on the Cartesian
  product of the alphabet, then on those
  pairs with each element repeated 16 times.
  The spurious concatenation failed on 0.49%
  of pairs or blocks. The spurious first-item
  rule failed on 1.96% of pairs, rising to
  7.84% for blocks. Separate practice made
  no errors on this panel. Python numbers
  passed every check at 16.67% coverage.
  The cycle saved 15.82% of original calls
  there against 14.52% with separate practice.
* Registration `d1e742d4`. No timings, new
  solver grades, dev or test. In
  `checkpoints/learning-value-20261221/` see
  `d28nx-results.json`, `d28nx-stress.json`,
  `d28nx.log`, `d28nxstress.log`,
  `launch/d28nxgrid.py`, `launch/d28nxcore.py`
  and `launch/d28nxstress.py`. 2026-12-30 Pacific.

## Before asking each item for a contrasting partner

Can the proposed function suggest a context
that exposes its own error? To test whether
items update the answer independently, a
neighbor making a different, nonempty
contribution may be a better probe than one
that disappears. A contrast on outputs
should also work when the input order has
little meaning.

* Use the same early learner and complete its
  missing singleton values. Test each item
  in both orders with another item. Prefer a
  different singleton answer that contributes
  data (nonempty sequence or nonzero number),
  then any different answer, then any other
  item. Take the first eligible partner in
  a fresh shuffled order for each item.
  Compare with the next member of a shuffled
  cycle, either extreme of the alphabet chosen
  to maximize input distance and independent
  random pairs at equal query cost. Keep
  all duplicates and also repeat active
  practice and completion without pair checks.
* Seed 68136115. Keep the schedule from
  [the cycle test](#covering-every-position-can-miss-a-rare-interaction)
  with fresh streams. Repeat on a new alphabet
  of evenly spaced multiples of four from
  −200 to 200. Separately challenge every
  learned rule on all ordered pairs and
  repeated blocks on its own alphabet.
  Verify against original programs without
  using the challenges to choose installations.
* Expect output contrasts to miss fewer
  interactions. For timing require all
  answers correct including the audit,
  at least 90% of active coverage and
  larger savings in ordinary calls on
  both alphabets and both inventories.
  Prefer a passing cycle if it works just
  as well. No claim about unrestricted inputs.
  Prefix `d28nz`. 2026-12-30 Pacific.

## All pairs pass on a range where longer requests fail

![Pairs and long blocks on different alphabets](../reports/learning-value-20261221/pair-tests-and-longer-inputs.png)

**Keep the timing claim restricted to the
original requests.** Changing the alphabet
to multiples of four gave perfect agreement
on all ordered pairs for every method. Even
[separate practice](#learning-pays-on-top-of-a-selective-cache)
missed wrong updates. Just 95.41% of its
stack replacements passed repeated blocks.
Testing every symbol with a contrasting
response passed 96.30% and did no better
than random tests. Skip new timing.

| Within each alphabet | Original stack | Scaled stack | Original numbers | Scaled numbers |
|---|---:|---:|---:|---:|
| Coverage after separate practice | 18.40% | 21.80% | 16.67% | 26.67% |
| Coverage after contrasts | 18.40% | 21.60% | 16.67% | 26.67% |
| Exact throughout, separate | 100% | 95.41% | 100% | 100% |
| Exact throughout, contrasts | 100% | 96.30% | 100% | 100% |
| Calls saved, separate | 15.97% | 19.26% | 14.52% | 24.25% |
| Calls saved, contrasts | 17.32% | 20.33% | 15.61% | 24.97% |

* On ordinary requests over multiples of
  four, contrast agreement reached 100%
  but fell to 99.9819% on alternating
  inputs. Separate practice reached
  99.9775% even on ordinary requests.
  These are agreements on predictions,
  including refusals. A shorter menu would
  have avoided some spurious coverage.
* On the original alphabet filling missing
  singletons alone left 97.87% of stack
  rules exact throughout. All pair methods
  agreed with the original on every check
  on these draws. This did not reproduce
  the same set of false proposals as
  [before](#covering-every-position-can-miss-a-rare-interaction).
  The new alphabet also changes congruence
  classes. Models were trained separately
  within each alphabet.
* Registration `54193195`. No dev or test.
  In `checkpoints/learning-value-20261221/`
  see `d28nz-results.json`, `d28nz.log`,
  `launch/d28nzgrid.py` and `launch/d28nzcore.py`.
  2026-12-30 Pacific.

## Before varying the length of a deliberate contrast

If increasing the number of items changes
what a function does, checking the same
pair twice in different orders can miss
the failure. Use the second call to change
the length at the same time. How costly
is a reliable check?

* Fit early and complete singleton entries
  as above. For every item choose a partner
  on a shuffled cycle or by differing output.
  Compare testing both orders as pairs with
  making the reversed test a pair of blocks
  of length 16 each, or using blocks in both
  directions. Keep the number of queries the
  same. Also try windows of 32 covering the
  alphabet in two orders, sorted or shuffled,
  pairing each window with its reverse. Keep
  track of both calls and symbols.
* Reproduce early proposals on the requests
  of the preceding passive tests, including
  the ones known to fail. Add fresh draws
  with seed 68138115 on each preceding
  alphabet and on integers from −200 to
  200 sampled without replacement to give
  the same alphabet size, keeping zero.
  On these matched alphabets, use the same
  stream of indices. Give the new draws
  separately. Audit each distinct candidate
  including the active practice control
  against all ordered pairs, both blocks of
  width 16, new random inputs, alternating
  and constant inputs and intermediate-length
  blocks of widths 3 and 8. Check original
  refusals as well.
* Expect long interventions to improve over
  pairs. Require zero errors across this
  reference, no more than 10% loss in
  coverage of accurate active procedures
  and fewer setup calls on both inventories.
  Prefer the least input work meeting these
  tests across orders. Count setup alone
  here, with the first direct 25% of a batch
  separated from discovery queries. Measure
  end-to-end cost before making any speed
  claim. Prefix `d28ob`. 2026-12-30 Pacific.

## A short test and a long reversal caught the false updates

![Length and partner interventions](../reports/learning-value-20261221/what-to-ask-after-serving-requests.png)

**Run the short pair, then reverse it and
repeat each member in a block.** Give each
item a partner with a different nonempty
response where possible. After completing
missing singleton values this caught every
observed error among the proposed rules.
It kept 100% of the accurate programs
replaced by separate practice, for stack
and Python numbers. No timing claim yet.

| Test on stack | Exact on original | On multiples of four | On irregular inputs | Setup calls | Setup symbols |
|---|---:|---:|---:|---:|---:|
| Separate practice | 100% | 95.41% | 95.83% | 100% | 100% |
| Fill missing values | 97.10% | 95.41% | 93.88% | 1.72% | 0.74% |
| Also sorted windows | 97.87% | 95.41% | 94.85% | 2.48% | 11.18% |
| Shuffled neighbor, short pair | 99.19% | 95.41% | 94.85% | 20.98% | 17.21% |
| Shuffled neighbor, short and long | 99.73% | 99.52% | 100% | 20.98% | 140.81% |
| Different output, short pair | 99.46% | 95.41% | 94.85% | 20.98% | 17.21% |
| Different output, short and long | **100%** | **100%** | **100%** | 20.98% | 140.81% |
| Different output, long in both orders | 100% | 100% | 100% | 20.98% | 264.40% |

* Setup relative to separate practice on
  the original alphabet excludes serving
  the requested initial 25% of a batch.
  Counting input symbols reverses the
  apparent advantage from counting calls.
  The mixed method took 24.91% of the calls
  and 157.03% of the symbols on numbers.
  Every method passed on numbers. Shuffling
  windows reproduced the sorted rates.
* On fresh draws alone both mixed methods
  passed 100% on all alphabets. Completing
  just missing values left 95.83%, 94.55%
  and 93.88% exact on stack respectively.
  Separate practice passed 100%, 95.41%
  and 95.83%. Mixed contrasts replaced
  18.40%, 20.80% and 18.40% of programs,
  respectively, across old and new draws.
  The irregular alphabet also proved unsafe
  for separate practice.
* Reconstructed past proposals where
  available. Checked the final answers on
  all ordered pairs, two repeated blocks
  with widths 3, 8 and 16, random streams,
  alternating inputs and constants, including
  failures. Accuracy here requires passing
  that panel. Equivalence outside this panel
  remains untested.
* Registration `191488f6`. No solve score,
  dev or test. In `checkpoints/learning-value-20261221/`
  see `d28ob-results.json`, `d28ob.log`,
  `launch/d28obgrid.py`, `launch/d28obcore.py`
  and `launch/d28nzcore.py`. 2026-12-30 Pacific.

## Before measuring how long the new learner needs

Fewer queries can mean more input symbols.
Does the learner that uses [short and long
interventions](#a-short-test-and-a-long-reversal-caught-the-false-updates)
earn back its discovery cost on a short
workload? Compare on the original alphabet
where separate practice also passed.

* Use dense service at the fresh seed 68138115
  as above. Serve the first 25% of the first
  batch directly for the new learner, then
  fit, complete its entries and run the mixed
  output contrast. Share the random partner
  orders across programs. Verify choices
  and work against the previous audit. Compare
  to direct execution, a duplicate direct
  control and separate practice. Use the
  same update execution for both learners.
  Compare against the direct outputs and
  refusals, including the first batch.
* Rotate independent processes after every
  batch as in [changing service](#learning-pays-on-top-of-a-selective-cache).
  Charge discovery, the direct teaching
  answers, queries, fitting, native model
  preparation, fallback and execution.
  Compare cumulative CPU and elapsed at
  every stopping time up to eight batches
  for each order and interpreter. No other
  timed study on the same cores. Use the
  ratio of median cumulative costs.
* Predict breaking even over either direct
  control by halfway through the schedule,
  with at least 5% saved on both clocks
  by the end, positive in every order.
  Prefer the new method over separate
  practice for speed only with at least
  2% saved on both clocks beyond the gap
  between the two controls. Keep accuracy
  on the other alphabets a separate question.
  Prefix `d28od`. 2026-12-30 Pacific.

## The first direct answers pay for learning at different rates

![Cumulative timing on dense demand](../reports/learning-value-20261221/when-requested-answers-pay.png)

**By halfway through this workload the new
learner saved time over both copies of direct
execution.** At the end it beat separate
practice on Python numbers by 6.61% CPU
and 6.74% elapsed. Separate practice was
faster on stack. This comparison uses only
the original alphabet, on which both passed
the [independent challenge](#a-short-test-and-a-long-reversal-caught-the-false-updates).

| Savings over direct at the end | Stack CPU | Elapsed | Numbers CPU | Elapsed |
|---|---:|---:|---:|---:|
| Repeat direct | 1.87% | 1.86% | 1.97% | 2.07% |
| Separate practice | 11.42% | 11.70% | 4.63% | 4.62% |
| Learn on requested answers | 9.63% | 9.70% | 10.93% | 11.05% |

* Over the second control, learning on
  requested answers saved 7.91% and 7.99%
  on stack, 9.14% and 9.17% on numbers.
  Even the smallest final savings in an
  order against either control were 5.94%
  and 6.00% on stack and 3.54% and 3.55%
  on Python. Versus separate practice the
  new method took 2.01% more CPU and 2.26%
  more elapsed on stack.
* At 50% of demand the savings against
  the first control were 8.48% and 8.86%
  on stack, 9.99% and 9.82% on numbers.
  On the very first batch the direct
  controls differed by 8.49% and 8.57% on
  stack and 13.53% and 13.85% on numbers.
  This leaves the crossover uncertain.
* Median cumulative costs include first
  answers, new probes, fitting, conversions,
  fallbacks and execution. Shared the random
  order used to propose neighbors. Verified
  selection and query charges against the
  preceding experiment. Rotated strategies
  after each batch on one separate core.
  No overlap of timing intervals. Verified
  every response including refusals. No
  solver grades, dev or locked test.
* Registration `c0043beb`. In
  `checkpoints/learning-value-20261221/` see
  `d28od-results.json`, `d28od.log`,
  `launch/d28odgrid.py` and
  `launch/d28odcell.py`. 2026-12-30 Pacific.

## Before balancing the order of every timing pair

[First-batch timing](#the-first-direct-answers-pay-for-learning-at-different-rates)
varied too much between identical
implementations. Previously the starting
position moved by two places for each
new stream order. Each learner therefore
saw only half the positions at a particular
stopping point. Balance this independently
on each order and batch.

* Keep the exact programs, requests,
  implementation, CPU set, duplicate direct
  control and shifts per batch. Run a complete
  rotation of starting positions per stream
  with fresh processes. Reverse the direction
  on odd streams. Reproduce every selection,
  answer digest and setup charge. Keep the
  original results out of the new estimates.
  Check that measured intervals never overlap.
* For each stopping point sum the cumulative
  costs across rotations within each stream,
  then take the ratio of medians over streams.
  Report the earliest point after which both
  clocks are better than both controls and
  stay ahead. Also require at least a 2%
  margin beyond the contemporaneous control
  gap at each remaining point for a reliable
  crossover. Keep the previous criteria for
  final savings and comparison against
  separate practice. Expect the first clear
  gain by halfway on both machines.
  Prefix `d28og`. 2026-12-30 Pacific.

## Before making the learner for requested answers reusable

Provide the simplest learned update as an
experiment module. An observer has the
answers already produced on the caller's
prefixes. It can make a small number of
deliberate checks and decline to replace
a procedure. Queries and refusals belong
to the caller. Expose no program IDs,
reference answers or stack-specific logic.

* Provide a plan reusable over functions
  that saw the same histories. Recover
  contributions from differences and
  selectors, including either end of a
  tuple. Complete missing singleton data
  and use [short and long contrasts](#a-short-test-and-a-long-reversal-caught-the-false-updates).
  Include incremental execution and decline
  on unfamiliar items. Unknown or inconsistent
  observations must not silently produce
  an answer. Document that the check can
  miss a counterexample.
* Require parity in proposed checks,
  acceptance, contributions and predictions
  with the research method on the archived
  cohorts and fresh draws in `d28ob`, all
  alphabets and both interpreters. Check
  the independent audit on the resulting
  machines. Exercise refusals, new symbols,
  unsupported and inconsistent replies,
  and replay of the guide example.
  Stop on divergence and report it.
  No timing transfer without a new timing
  check. Prefix `d28oh`. 2026-12-30 Pacific.

## Replaying the reusable prefix learner

**Scope update, 2026-12-30.** The 100%
agreement below is specific to this panel.
A [new joint fit](traced-merging-updates.md#matching-local-operations-is-insufficient-on-mixed-inputs)
on irregular stack inputs accepted incorrect
rules. Keep checking the teacher where
mistakes matter.

[PrefixPlan](../experiments/traced_fragments/prefix_updates.py)
takes the histories a caller had to serve
and their answers. Its only access to the
teacher is by asking for the final answers
on additional inputs. The [guide example](../docs/GUIDE.md#learn-from-prefix-answers-already-requested)
shows the batch and incremental interfaces.

| Machine | Installed on ordinary symbols | Scaled | Irregular | Fit and queries reproduced | Audit agreement |
|---|---:|---:|---:|---:|---:|
| Python numbers | 16.67% | 26.67% | 16.67% | 100% | 100% |
| Stack programs | 18.40% | 20.80% | 18.40% | 100% | 100% |

* Replayed the [short and long checks](#a-short-test-and-a-long-reversal-caught-the-false-updates)
  across the original and fresh stream
  orders. The proposals installed, their
  contribution tables, refusals, queries in
  order and charges matched the research
  implementation exactly. Checked each
  installed rule on its input histories.
* For every installed rule, final answers
  matched both the original teacher and a
  separate implementation of the predicted
  update on all ordered pairs of blocks
  of lengths 1, 3, 8 and 16, and on new
  ordinary, constant and alternating streams
  through length 32. [Tests](../tests/test_traced_prefix_updates.py)
  include an exception missed by all the
  rule's checks. Keep the teacher available.
  The [research timings](#the-first-direct-answers-pay-for-learning-at-different-rates)
  do not establish the speed of this module.
* Registration `6e720cb9`. In
  `checkpoints/learning-value-20261221/` see
  `d28oh-results.json`, `d28oh.log`,
  `launch/d28ohgrid.py`. 2026-12-30 Pacific.

## Before timing the reusable prefix learner

The [public module](#replaying-the-reusable-prefix-learner)
computes intermediate values even for the
queries on which it only needs a final answer.
It also calls an incremental Python method
for each arrival. How much of the savings
survive that simpler interface?

* Repeat the [balanced comparison](#before-balancing-the-order-of-every-timing-pair)
  on each machine with the same fresh orders,
  request schedule, paid setup, direct controls
  and research learner trained on prefixes.
  Replace the separate-practice slot with the
  reusable plan. Serve all learned results
  through its public method and batch the
  remaining programs exactly as before.
  Include plan construction and checking.
  Check outputs and refusals, selected
  operations, and probe charges. Lock the
  module at `96fdf7f0`.
* Predict a smaller saving on numbers than
  on stack. Require 5% saved by the end
  versus both direct controls in median CPU
  and elapsed, ahead on every order. If
  the public learner misses or falls behind
  the research version by over 2% plus
  the control gap on either clock, profile
  the difference before recommending it
  for speed. No new alphabets, solver
  score or dev. Prefix `d28oi`.
  2026-12-30 Pacific.

## Learning on requests paid by 37.5% of demand

![Cumulative CPU with a balanced timing order](../reports/learning-value-20261221/learning-after-balanced-timing.png)

**The same crossover on both machines.**
At 37.5% of this dense workload, learning
from answers to earlier requests saved
at least 4.45% on stack and 7.53% on
Python numbers against both direct controls
on both clocks. Each saving exceeded the
control gap by over 2 percentage points
from there on. The first sustained lead
ignoring that margin was at 25% on numbers
and 37.5% on stack.

| Final savings from using previous answers | Stack CPU | Elapsed | Numbers CPU | Elapsed |
|---|---:|---:|---:|---:|
| vs direct | 9.66% | 9.64% | 11.50% | 11.50% |
| vs repeat direct | 9.05% | 9.01% | 10.94% | 10.94% |
| vs separate practice | 0.47% | 0.46% | 3.67% | 3.68% |

* **No clear speed preference between learners
  on stack.** Reversing the earlier ordering
  left a gap smaller than the difference
  between duplicate direct jobs, 0.67% CPU
  and 0.68% elapsed. On numbers the median
  advantage over separate practice survived
  the 0.63% gap on both clocks. An individual
  order used 0.01% more CPU.
* Against either direct control, minimum
  final savings over orders were 5.11% CPU
  and 5.14% elapsed on stack, 6.87% CPU
  and 6.88% elapsed on numbers. The first
  batch alone was up to 9.79% slower on stack.
  These timings use the research implementation,
  original alphabet and every intermediate
  answer. They do not apply to sparse demand.
* Verified every starting position, disjoint
  timing intervals, answer and refusal digests,
  selection and probe charges. Summed by
  stream across rotations, then compared
  median cumulative costs including setup.
  Registration `23e2b6dc`. In
  `checkpoints/learning-value-20261221/` see
  `d28og-results.json`, `d28og.log`,
  `launch/d28oggrid.py` and
  `launch/d28odcell.py`. 2026-12-30 Pacific.

## Before attributing the extra cost of the public learner

On Python numbers the [public learning plan](#replaying-the-reusable-prefix-learner)
used 2.66% more CPU and 2.56% more elapsed
than the research implementation, larger
than the 0.34% and 0.28% control gaps. The
stack run is still underway. Measure the
parts that differ before changing code.

* Use the same orders and ordinary alphabets,
  recorded prefix replies and fresh teacher
  calls to construct a replay. Freeze all
  transcripts. Time fitting and testing with
  the same replies in memory, separately
  from using the installed rules on the rest
  of the dense workload. Check selections,
  queries, answers and refusals with the
  preceding runs. Use CPU and monotonic elapsed
  medians per order with balanced rotations,
  changing direction on alternate orders.
  Time an identical public control.
* Include the research implementation, public
  method and a different batch evaluator for
  the same rules. On a known probe compute
  only the final value. On a request dispatch
  once on the operation and use scans. Keep
  refusal on unseen items, including those
  that could not change the answer. Keep
  the incremental interface. Test each change
  on its own stage.
* Expect most of the excess cost to come
  from serving. Choose a change only with 20%
  savings on both clocks for that component
  against both public controls across both
  interpreters and a gain projected over 0.5%
  of a full job on at least one. Otherwise
  leave the module simple. This attribution
  excludes actual teacher time, direct service
  and setup. Validate any speed claim on the
  whole job. Prefix `d28ok`. 2026-12-30 Pacific.

## The caller and the learner need different answers

![Measured preparation and execution with identical replies](../reports/learning-value-20261221/learning-vs-serving-prefix-updates.png)

**Use the final answer for a probe and a scan
for a full sequence.** On stack 80.32% of
excess CPU and 80.27% of excess elapsed over
the research version came from serving. On
Python numbers the shares were 55.96% and
55.99%. Both changes cleared the component
screen.

| Compared with the original public code | Fit CPU saved | Fit elapsed | Serve CPU saved | Serve elapsed |
|---|---:|---:|---:|---:|
| Stack | 24.66% | 24.78% | 38.36% | 38.28% |
| Python numbers | 55.75% | 55.75% | 24.23% | 24.24% |

* The duplicate public control gave savings
  for the new approach of 33.54% CPU and
  33.55% elapsed on stack fitting, 38.32%
  and 38.27% on stack serving. On Python
  numbers they were 53.88% and 53.87%
  for fitting, 22.83% and 22.83% for serving.
* To estimate scale, divide the difference
  in median component time by the [balanced
  research time](#learning-on-requests-paid-by-375-of-demand)
  per rotation. On Python the projections for
  a full job are 1.19% CPU and 1.18% elapsed
  saved on checks and 0.72% on each clock on
  service. Stack projections are 0.10% on each
  for checks and 0.36% on each for service.
  This calculation excludes any change in
  teacher cost or interaction with the rest
  of execution. It is a projection only.
* Warm timings on one core, rotating methods
  separately for each part, taking medians
  within order then over orders. Reconstructed
  the previous direct inputs and replies,
  including refusals. Timed fitting with those
  replies already available and timed just
  the installed procedures for service.
  Matched all queries, chosen methods, tables,
  answers and decisions. Checked refusal on an
  unseen symbol. No teacher time or setup.
  Registration `d1e5642e`. See
  `checkpoints/learning-value-20261221/` for
  `d28ok-results.json`, `d28ok.log`,
  `launch/d28okgrid.py` and
  `launch/d28okcore.py`. 2026-12-30 Pacific.

## Before publishing and timing the batch evaluator

Keep the same learning and incremental
API. Compute just the last answer on a
known check. On materialized requests
dispatch once and scan. Keep the streaming
path for iterators, including early refusal.

* Repeat the [public audit](#replaying-the-reusable-prefix-learner)
  across all machines, orders, alphabets
  and stress inputs. Require every decision,
  query, answer and refusal to agree. Check
  each operation against its own incremental
  method on materialized inputs and iterators,
  including a skipped unknown input. Recheck
  the guide example.
* Repeat the [balanced workload](#before-balancing-the-order-of-every-timing-pair)
  with direct, repeat direct, old public and
  new public implementations. Fix the old
  code by commit and digest. Verify all
  outcomes and charges on the same original
  alphabet. Compare cumulative time including
  learning by the same medians after summing
  balanced rotations. Seek savings at the end
  of 5% against each direct execution on both
  clocks with every order ahead, and improvement
  over old public timings greater than the
  duplicate control gap for attributing a
  whole-job gain to the code change. Expect
  the latter on numbers only. Prefixes
  `d28ol` and `d28om`. 2026-12-30 Pacific.

## The original public learner saved time on both machines

![Public learning on both workloads](../reports/learning-value-20261221/public-prefix-learner-timing.png)

**The public learner at `96fdf7f0` beat
both direct controls on both clocks in
every order by the end.** The prediction
of less improvement on Python numbers held.
Use these numbers for the original version
before the batch changes.

| Final savings | Stack CPU | Elapsed | Python CPU | Elapsed |
|---|---:|---:|---:|---:|
| vs direct | 9.95% | 9.97% | 7.78% | 7.82% |
| vs repeat direct | 9.53% | 9.52% | 7.47% | 7.56% |
| vs research code | 0.71% | 0.72% | −2.66% | −2.56% |

* Minimum savings against either direct
  implementation were 8.79% CPU and 8.78%
  elapsed on stack and 6.46% and 6.45%
  on numbers. On both machines the first
  sustained lead was at 37.5%. To exceed
  the control gap by 2 points on both clocks
  required 50% of the workload on stack and
  37.5% on numbers.
* The final control gaps were 0.46% CPU
  and 0.50% elapsed on stack, 0.34% and
  0.28% on numbers. Public versus research
  changed sign across stack orders. On
  numbers the cost difference justified
  [timing individual parts](#the-caller-and-the-learner-need-different-answers).
* Included plan construction, paid checks,
  direct teaching answers, learned updates
  and fallback, on the original alphabet,
  requesting every intermediate output.
  Verified balanced rotations and disjoint
  intervals. All decisions, response digests
  and probe charges matched the original.
  Added an explicit import of the private
  stack engine to the timing driver during
  Python timings, before any stack worker.
  The timed code and module were unchanged.
* Registration `26d49dc1`. In
  `checkpoints/learning-value-20261221/` see
  `d28oi-results.json`, `d28oi.log`,
  `d28oi-import.log`, `launch/d28oigrid.py`,
  `launch/d28oicellv1.py`, `launch/d28oicell.py`
  and `launch/d28odcell.py`. 2026-12-30 Pacific.

## Batch serving preserved the decisions and the refusals

**The [batch implementation](../experiments/traced_fragments/prefix_updates.py)
reproduced 100% of the original learner's
checks, installed rules, contributions,
refusals and audited predictions.** The
interface in the [guide](../docs/GUIDE.md#learn-from-prefix-answers-already-requested)
is unchanged. Passing a list or tuple uses
the batched scan. A stream of unknown
length can still stop at the first
unfamiliar symbol.

* Repeated the [public audit](#replaying-the-reusable-prefix-learner)
  on ordinary, scaled and irregular inputs
  for Python numbers and stack programs.
  At each stress input checked the probe's
  final-only calculation and compared every
  cumulative prediction with an iterator
  using incremental updates. Matched the
  separate implementation and the teacher
  on final answers.
* [Tests](../tests/test_traced_prefix_updates.py)
  compare both forms with the incremental
  cursor for all operations. Include an
  unknown item that need never be selected
  by the rule. The [finite check caveat](#replaying-the-reusable-prefix-learner)
  still applies. No inference-time speed claim
  from this verification.
* Registration `bb189eb6`. In
  `checkpoints/learning-value-20261221/` see
  `d28ol-results.json`, `d28ol.log` and
  `launch/d28olgrid.py`. 2026-12-30 Pacific.

## Before learning a shorter challenge from previous failures

A [short pair followed by a long reversal](#a-short-test-and-a-long-reversal-caught-the-false-updates)
covers the finite audit but takes more input
symbols than separate practice. Can the
learner pay for fewer long checks by using
**how other proposals failed**? This uses the
idea of selecting tests by [previous outcomes](traced-identifying-a-changed-machine.md#old-response-tables-teach-challenges-on-a-different-machine).

* Keep the public proposal, any missing
  singletons, partner order and every short
  pair. Only if the short tests pass, keep
  the long test for 25% of the anchors,
  rounding up. Compare also at 12.5% and
  50%. Reconstruct all replies for the old
  and fresh cohorts on the three alphabets
  and both machines. Keep the existing full
  check as reference. Require no errors on
  the independent audit of ordered repeated
  blocks and fresh long streams. Recheck
  that the full decisions match exactly.
* Rank a proposed test by how often a test
  with a similar input or predicted answer
  refuted another proposal. Build individual
  histograms over rank of the anchor and
  partner and their separation, absolute
  magnitude, amount contributed and predicted
  answer magnitude. Use quantile bins, reduce
  the influence of repeated appearances by
  giving each failed proposal unit total
  mass over the tests that exposed it, and
  give the background unit mass over all
  its tests. Add a uniform pseudocount and
  sum the log ratios. Train only on the old
  cohorts, excluding every appearance of the
  target procedure. Hold the fresh orders,
  including irregular inputs, for transfer.
  Only stack has demonstrated a need for
  long checks. Include numbers for regression.
* Compare a fixed random order, largest input
  magnitude, largest predicted answer and
  evenly spaced input ranks. Seed 688204.
  Give no learner the refuting input or
  the teacher answer from its target. Track
  the concentration of the long failures by
  procedure and the share of checks catching
  them. Count queries and symbols separately,
  including singleton completion and short
  tests. Do not charge a rejected proposal
  for the long test it would never receive.
* Seek all correct installations, 100% of
  the full method's verified coverage, at
  most 40% of its symbols at 25% of anchors,
  and a gain over random and the best simple
  rule on exposing failures on fresh orders
  before crediting learning. A single source
  of failures is insufficient for a transfer
  claim. This is a replay with previously
  paid checks, no speed claim, dev or locked
  test. Prefix `d28oo`. 2026-12-30 Pacific.

## Learning still pays after batching but the incremental gain varies

![Balanced timing of the batch learner](../reports/learning-value-20261221/batch-prefix-evaluation.png)

**The [public learner](../experiments/traced_fragments/prefix_updates.py)
at `a20e2230` earned back its checks on
both machines.** Its final median savings
exceeded 5% against each direct control on
both clocks. Batching itself had a smaller
and less consistent effect.

| Final savings | Stack CPU | Elapsed | Python CPU | Elapsed |
|---|---:|---:|---:|---:|
| vs direct | 9.48% | 9.49% | 8.26% | 8.23% |
| vs direct repeat | 9.60% | 9.67% | 5.30% | 5.28% |
| vs earlier public | 0.93% | 0.93% | −0.06% | −0.09% |
| Direct repeat vs direct | −0.14% | −0.20% | 3.12% | 3.11% |

* Minimum savings against either direct
  control across orders were 8.27% CPU
  and 8.26% elapsed on stack, 3.21% for
  each on numbers. Including all startup
  and paid probes, the first sustained lead
  over both controls was at 25% on stack,
  37.5% on numbers. Requiring 2 points more
  than the duplicate gap delayed that to
  37.5% and 75% respectively.
* The gain over [the earlier learner](#the-original-public-learner-saved-time-on-both-machines)
  exceeded the control gap at the end on
  stack alone, opposite to the prediction.
  Even there the worst order cost 2.21%
  more CPU and 2.18% more elapsed. On
  numbers the lead over the earlier learner
  started at 6.17% CPU and 6.15% elapsed
  and disappeared by the end. Retain the
  simpler final-only calculation for checks.
  Do not extrapolate its isolated timing to
  the full job.
* Used the original alphabet, all intermediate
  answers, direct teaching and fallback. Checked
  response digests, charges, decisions, the old
  code against `96fdf7f0`, every position in
  the rotations and disjoint time windows.
  These workloads test learning to execute
  programs. They do not measure solve rate.
* Registration `bb189eb6`. In
  `checkpoints/learning-value-20261221/` see
  `d28om-results.json`, `d28om.log`,
  `launch/d28omgrid.py`, `launch/d28omprior.py`,
  `launch/d28omold.py`, `launch/d28oicell.py`
  and `launch/d28odcell.py`. 2026-12-30 Pacific.

## Previous failures rank long checks but cannot safely remove them

![How often shorter checks catch a wrong update](../reports/learning-value-20261221/ranking-long-validation-probes.png)

**Keep full validation.** After the short
pairs, ranking the long checks using
previous failures exposed 85.71% of the
remaining bad stack proposals on fresh
orders at the main budget. Random order
exposed 71.43%. The accepted rules were
only 99.31% correct on the independent
audit, against 100% with full checks.

| Long checks | Learned detection | Random | Correct among accepted | Calls | Symbols |
|---|---:|---:|---:|---:|---:|
| None | 0.00% | 0.00% | 95.36% | 54.64% | 6.45% |
| 12.5% | 64.29% | 64.29% | 98.29% | 60.44% | 18.41% |
| 25% | 85.71% | 71.43% | 99.31% | 66.24% | 30.37% |
| 50% | 92.86% | 92.86% | 99.65% | 77.39% | 53.38% |
| All | 100.00% | 100.00% | 100.00% | 99.70% | 99.38% |

* Fresh stack orders, pooled across the
  original, scaled and irregular alphabets.
  The last three columns use the learned
  ranking. Each method retained 100% of
  the originally verified rules. Calls and
  input symbols include completion and the
  short pairs, relative to the original
  mixed schedule. A short failure now avoids
  the long checks in this replay. Rounded up
  the budget within each proposal.
* At 25%, testing large inputs, large
  predicted answers or evenly spaced ranks
  each exposed 64.29%. Earlier stack orders
  gave 80.00% detection for the learned
  order and 40.00% for random. The most
  common offending procedure accounted
  for 80.00% of earlier failures and
  50.00% of fresh failures. The average
  share of long checks exposing a bad
  rule jumped from 2.18% to 44.20%.
  Limited evidence for transfer. Python
  numbers had no such failures to detect.
* Excluded every appearance of a target
  procedure from its training. Reconstructed
  all decisions and charges for the full
  mixed test. Every rule it rejected after
  the short checks also failed the independent
  [stress audit](#a-short-test-and-a-long-reversal-caught-the-false-updates).
  The first driver compared a single direction
  with a historical two-direction check and
  stopped at its charge assertion. Corrected
  the reference to use the complete mixed
  schedule. No timings, dev or locked test.
* Registration `49680042`. Under
  `checkpoints/learning-value-20261221/`
  see `d28oo.log`, `d28oofix.log`,
  `d28oo-frozen.json`, `d28ooscore.log`,
  `d28oo-results.json`,
  `launch/d28oogather.py`, `launch/d28oocore.py`,
  `launch/d28ooget.py`, `launch/d28oofix.py`
  and `launch/d28ooscore.py`. 2026-12-30 Pacific.

## Before choosing what to remember after learning an update

Does a learner still pay when callers
change how much intermediate work they
ask for? A cheap update can cost less
than a lookup followed by rebuilding a
row. **Learn and remember different things.**
Use a cache for calls still executed by
the teacher. Run learned functions once
over the requested streams, with no cache
writes for their outputs.

* Use [the changing demand schedule](#learning-pays-on-top-of-a-selective-cache)
  on both machines, including the earlier
  orders and their reversals. Fit the current
  public rule only on the first quarter of
  the first batch requesting every prefix.
  Keep every check. Teach from those paid
  answers. Retain the installed functions.
  Verify all returned values and refusals,
  query charges, decisions and cache contents.
  No access to future demand.
* Compare direct execution, caching every
  direct call, [selective caching](#learning-pays-on-top-of-a-selective-cache)
  at 20% within-batch reuse and a repeat of
  that control. For the new method use
  selective caching on the teacher and use
  the installed rules on all subsequent
  requests. Compare remembering all teacher
  calls, also remembering learned answers,
  and using learned rules only on dense
  requests with little duplication. For
  rules answering only the final request
  use their final-only method.
* Balance every position within a batch
  across rotations and include all startup,
  learning and checks, conversions and
  reconstruction. Keep a single warm process
  per strategy in each rotation and require
  disjoint timing intervals. Sum over rotations
  per order. Compare median costs and minimum
  savings across orders. Also check the bill
  if demand stops after each batch. A policy
  that has not learned cannot spend on probes.
* Expect savings of at least 3% on CPU and
  elapsed against each selective control on
  both machines, exceeding their absolute
  difference, with a lead in every order.
  Compare to always caching too. To credit
  skipping writes for learned outputs require
  a lead over caching them above the duplicate
  gap when caching the same teacher calls.
  Expect small or negative gains on short
  jobs. Execution only. No search scores, dev
  or locked test. Prefix `d28or`. 2026-12-30
  Pacific.

## Learning still saves time when demand changes

![Learning and caching as the requests change](../reports/learning-value-20261221/what-to-remember-when-requests-change.png)

**Learn from first answers even with a good
cache.** Against the faster selective cache,
the [prefix learner](../docs/GUIDE.md#learn-from-prefix-answers-already-requested)
saved **3.73% CPU and 3.81% elapsed** on
stack and **6.94% on both clocks** on Python
numbers. It passed the test in both settings.
Whether to cache the learner's own answers
had a smaller and inconsistent effect.

| Savings with selective caching of teacher answers | Stack CPU | Elapsed | Python CPU | Elapsed |
|---|---:|---:|---:|---:|
| vs direct execution | 7.89% | 7.89% | 12.68% | 12.68% |
| vs cache everything without learning | 5.96% | 5.95% | 10.82% | 10.81% |
| vs selective cache | 4.69% | 4.69% | 7.80% | 7.79% |
| vs selective cache repeat | 3.73% | 3.81% | 6.94% | 6.94% |
| vs also caching learned answers | 0.62% | 0.70% | −1.27% | −1.27% |
| vs always caching teacher answers after learning | −2.95% | −2.97% | 2.93% | 2.93% |

* The smallest savings vs either selective
  control across orders were 2.80% CPU and
  2.89% elapsed on stack and 5.08% on both
  clocks on numbers. Median savings on
  both clocks in each setting exceeded the
  gaps between controls, 1.00% and 0.92%
  on stack and 0.92% on both for numbers.
  Keeping the teacher cache always active
  saved the most on stack. Also caching
  learned answers selectively saved the
  most on numbers.
* Stopping after the first batch would cost
  an extra 4.97% CPU and 4.92% elapsed on
  stack and 2.53% on both for numbers against
  the primary selective control. The median
  savings against both controls persisted
  from 8.33% of the workload. A lead in
  **every** order on both clocks persisted
  only from 79.17%. Orders include reversed
  demand. Learning waits for full traces.
* 100% of answer and refusal digests matched
  direct execution. Checked every learned
  choice, probe total, cache decision and
  cached answer. Each batch was timed with
  balanced positions, warmed code, disjoint
  intervals and all learner costs. Other jobs
  used separate logical CPUs. The terminal
  watcher closed early. The capped service
  completed both workloads and all checks.
  These results concern execution on the
  original alphabet. They establish neither
  accuracy on new symbols nor a solve gain.
* Registration `c56b12d8`. See
  `checkpoints/learning-value-20261221/` for
  `d28or-results.json`, `d28or-numbers.json`,
  `d28or-stack.json`, `d28or.log`,
  `study-d28or.log`, `launch/d28orgrid.py`,
  `launch/d28orcell.py`, `launch/d28npcell.py`,
  `launch/d28nscell.py` and `launch/d28odcell.py`.
  2026-12-30 Pacific.
