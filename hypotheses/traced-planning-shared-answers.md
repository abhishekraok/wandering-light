# Can programs learned by search replace each other's calls?

## Before planning the whole set of answers

[Predicting one more answer](traced-learning-to-read-answers.md)
assumed some procedures were already running.
Now suppose a caller wants **all** of the results
on each request. Which procedures should the
system actually run? This is a version of
[multiple-query optimization](https://drum.lib.umd.edu/items/dc467374-f73b-42c6-8298-8a4a745191e1).
Here we see only the old calls and answers.
We have to learn the relationships before
using them. A false one can break every later
calculation that depends on it.

* Use the earlier sequence and integer procedures
  in `wxs-frozen` and the separate inventory in
  `d28er-inventory`. Run each collection and
  machine separately. No names or code used
  to predict answers. Preserve the output type
  of each routine. Compare values as integers
  or sequences of typed items, including nested
  items. A text input is available as characters
  and as character codes.
* Ask about the same nonempty inputs for all
  routines. Try to obtain each answer directly
  from the input or from a single other answer
  by identity, negation, absolute value, adding
  or subtracting one, doubling, squaring, taking
  length, reversing, sorting, keeping first
  occurrences, dropping the first or last,
  taking the first or last, minimum, maximum or
  sum. Use numerical operations only on integers,
  and numerical reductions only on integer lists.
  Admit an edge only when it reproduces every
  training answer exactly and the target varies.
  Include answers reachable from the input
  by up to **two** operations for free, even
  when the intermediate procedure is absent.
  No missing result in a learned relation.
* **Fewest original calls in this model.**
  Close the free set under the directed edges.
  In the remaining graph contract strongly
  connected components. Each source component
  requires a direct call to a member. One
  such call suffices since it reaches every
  member. The resulting acyclic graph is
  reachable from its sources. Use the first
  member in fixed inventory order. Extend
  breadth first from free results and those
  original calls. Check the optimum against
  exhaustive enumeration on small graphs.
  This minimizes the number of direct calls
  for fixed available edges. It does not
  minimize time or guarantee validity.
* Contrast input expressions alone, sharing
  equal outputs alone beyond that, a single
  ordered pass using earlier results, and
  the graph plan. Charge a direct call if
  the proposed calculation lacks an answer.
  Report the share of all procedures completely
  reproduced without direct calls, the share
  actually needing another procedure, calls
  saved after fallback, and agreement for
  whole procedures and individual proposals.
  Count a refusal as a failure of a replacement.
  Include all procedures in the population.
* Fit on the short prefixes of ordinary
  streams over the small alphabet, then
  separately include repeated, alternating,
  and ordinary inputs over the full alphabet.
  Use up to length 8 in the first fit and 16
  in the second. Freeze before independently
  testing common and fresh inputs up to
  length 32, including patterned streams.
  Fresh inputs include numerical values up
  to magnitude 250 and control characters in
  addition to printable ASCII. Use seed
  785209. Verify using teacher outputs and
  track whether a failed replacement reflects
  an error one step away or inherited one.
* Expect at least 5 points of additional
  completely recovered procedures beyond
  input expressions and equality on stack
  and on a Python group, especially with
  short answers. Require that gain on the
  later inventory with at least 99% of
  proposed procedures fully correct and
  99.9% agreement per predicted output
  before timing. To credit planning over
  ordered reuse require a further two
  points and no loss of accuracy. No
  dev, test or synthesis score claim.
  Evidence in `checkpoints/learning-value-20261221/`,
  prefix `d28pt`. 2026-12-30 Pacific.

## A few simple relationships supply many of the Python answers

![Recovering answers from shared calls](../reports/learning-value-20261221/one-answer-for-another.png)

**Use the other programs as candidate inputs.**
On the later inventory this added 5.60 points
of complete recovery on stack, 26.67 on Python
numbers and 25.00 on Python text over using
the input and equality alone. All three passed
the screen for timing. Planning the full graph
instead of going in order added 1.60, 0.00 and
2.78 points respectively. Only text passed
the extra planning threshold on that inventory.

| Later inventory | From input | Add equality | Earlier calls | Joint plan | Joint proposals passing all checks |
|---|---:|---:|---:|---:|---:|
| Stack | 1.60% | 1.60% | 5.60% | 7.20% | 100.00% |
| Python numbers | 1.67% | 1.67% | 28.33% | 28.33% | 100.00% |
| Python text | 0.00% | 0.00% | 22.22% | 25.00% | 100.00% |

* Wide training. The share of calls avoided
  equalled complete recovery, with 100.00%
  agreement and no fallback on that inventory.
  With narrow training, only 81.82% of stack
  and 94.44% of numerical proposals passed.
  On text, narrow training covered 27.78%
  successfully. The wider check sometimes
  loses a rule that would pass this audit.
* On the earlier inventory wide plans recovered
  26.79%, 58.16% and 52.68%. The earlier
  stack plan passed on only 81.52% of proposed
  procedures despite 99.00% agreement per
  prediction. In a follow-up inspection every
  first failure involved a refusal or fallback.
  The reference procedure refused in 82.35%
  of those examples. A rule that returns a
  value after the original ran out of fuel
  is dangerous. There were no failures due
  solely to inheriting an incorrect answer.
* **A useful control emerged after the run.**
  Of the links between procedures in later
  plans, 100.00% for Python numbers, 77.78%
  for text and 0.00% for stack extended the
  parent code by one operation. The learner
  used no code. An executor with access to
  source can share prefixes directly. Compare
  with that too. Fitting alone already needed
  175.48% to 184.49% as many original calls
  as the later checks. No speed claim yet.
* Tested the call minimum against exhaustive
  search on small directed graphs. Replayed
  each replacement, with direct fallback on
  missing predictions. The checks are finite.
  Registration `299f916d`. See
  `checkpoints/learning-value-20261221/` for
  `d28pt-frozen.json`, `d28pt-results.json`,
  `d28pt-links.json`, `launch/d28ptcore.py`,
  `launch/d28ptgrid.py`, `launch/d28ptscore.py`
  and `launch/d28ptlinks.py`. 2026-12-30 Pacific.

## Before timing a service that returns the entire table

The later plans passed the audit. **Does the
caller save any time?** A shared answer can
itself be expensive, some calls are cheap,
and learning has to be paid for somewhere.
A second question is whether simply seeing
the original programs makes learning unnecessary.

* Use the later inventory and refit the wide
  plan from scratch. Check against the frozen
  dependencies. Ask for all answers on a fresh
  independent workload of nonempty inputs,
  half common and half from the wider ranges
  above. Include ordinary, constant and
  alternating inputs, lengths from 1 through
  32, and repetitions across requests. Use
  seed 801947. Retain the same teacher
  interface for discovery. Include the cost
  of obtaining every demonstration, fitting
  the plans, responding and fallback. In
  service, deliver all original outputs with
  the original types. No per-program
  canonicalization of direct results required.
* Compare ordinary calls, deriving from earlier
  calls and joint reuse. On Python also compare
  evaluating every identical prefix just once
  within a batch with the source available.
  Give this same sharing to joint and ordered
  reuse as well. Charge the ordinary discovery
  bill even when receiving code access later.
  On stack, share input encoding where possible
  and use the same native probe in every
  condition. Warm compiled code and imports.
  Reset between timing cells. Keep inputs and
  order identical, include batch preparation
  and materializing answers. Use batch size
  128, rotate method order across three
  repetitions, run sequentially. Record CPU
  and elapsed at service lengths of 1, 4 and
  16 times the training workload in input
  rows, with full discovery at each length.
  Serving starts again on each repeat.
* Before claiming any saving require exact
  agreement with direct calls on **all**
  answers, including refusal. Check the
  direct implementation against the original
  teacher. Verify the output of every paid
  call or reconstruction against independent
  reference results outside timing.
* I expect at least 10% saved on both
  median clocks on one Python group at
  the longest job, and no such gain on
  stack. Require savings in each rotation
  too. To credit planning separately require
  2% on both over the earlier-only plan.
  To recommend learning when code is available
  require at least 5% over exact prefix reuse
  on both and no regression across rotations.
  Account for refusals separately on any
  failure. No claim about an unknown workload,
  original solver accuracy or unbounded length.
  Prefix `d28pw`. 2026-12-30 Pacific.

## Before learning from answers the caller already needs

Separate teaching can cost more than all the
saved work. In the first timing rotation, service
alone saved roughly a quarter of CPU on the
later Python groups. Paying for discovery erased
the savings. On stack, even the service stage
saved less than the target. While those repeats
finish, register a different learning protocol
for Python. It is useful only if it survives
new workloads without mistakes.

* Use a new service stream with seed 815217
  and the same mixture of requests, limits and
  batch interface. Start with **no demonstrations**.
  Run everything directly for the first batch
  and learn the earlier and joint plans from
  exactly those requests. The learner sees
  the input and output types and values.
  No invented questions. Count every operation
  in observing the replies, computing the
  plan and serving the remaining requests.
  Keep separate fresh processes with warm
  imports, rotate methods and compare both
  clocks over three orders. Compare ordinary
  calls, prefix reuse with code access, and
  learned joint and ordered reuse with and
  without access to code at execution.
* Try a cheaper joint fit using only the
  first eighth of the initial batch to
  propose the plan. Check each proposed edge
  on the remainder before using it. On failure
  use the direct call in its place. Never
  skip a call on the initial batch. Fit nothing
  on the later requests. Track fallbacks and
  the share of original calls actually saved
  on the complete workload. Independently
  compare every output and refusal against
  the same external interface as before.
* Use the two later Python inventories.
  Before recommending a method, replay its
  discovery on another independent stream
  (seed 815218, then 815219), including
  deployment through four times the former
  wide discovery workload. Time only the
  primary workload. First consider joint
  learning with the full initial batch. If
  it fails, consider the screened fit then
  ordered reuse. For any recommendation
  require exact agreement on all streams,
  a median saving of at least 10% over
  ordinary calls on both clocks and a
  saving on each rotation at the long
  horizon. Report shorter horizons too.
  As before require 2% for planning over
  ordered reuse and 5% over direct prefix
  sharing when code is available. No stack
  accuracy or speed claim from this. Prefix
  `d28py`. 2026-12-30 Pacific.

## Buying demonstrations separately erases the savings on every machine

![Serving cost with and without acquiring demonstrations](../reports/learning-value-20261221/price-of-sharing-answers.png)

**Keep direct service if the system has to
collect the demonstrations. Share literal
prefixes on Python when code is available.**
Every measured method reproduced 100% of
teacher outputs, including refusals. None
needed fallback. At the longest workload
joint learning cost more than direct service
even on the numerical programs, where it
replaced 28.33% of calls after setup.

| Interface at 16× | Machine | Serving CPU alone | Total CPU | Total elapsed |
|---|---|---:|---:|---:|
| Earlier calls | Stack | 99.48% | 105.82% | 105.84% |
| Joint | Stack | 96.97% | 103.19% | 103.21% |
| Earlier calls | Numbers | 75.57% | 110.78% | 110.72% |
| Joint | Numbers | 74.68% | 109.14% | 109.14% |
| Code | Numbers | 40.71% | 40.71% | 40.72% |
| Code and earlier calls | Numbers | 41.19% | 75.33% | 75.35% |
| Code and joint | Numbers | 39.80% | 73.12% | 73.12% |
| Earlier calls | Text | 79.10% | 185.84% | 185.85% |
| Joint | Text | 75.42% | 186.11% | 186.10% |
| Code | Text | 60.56% | 60.56% | 60.56% |
| Code and earlier calls | Text | 57.26% | 168.21% | 168.24% |
| Code and joint | Text | 58.69% | 168.62% | 169.08% |

Times are ratios of medians to direct evaluation
on each machine. At 16× the direct CPU times
were 83.24 s for stack, 1.96 s for numbers and
0.53 s for text. Even including discovery, the
joint learner made only 99.05%, 77.92% and
81.25% as many calls respectively. There is
no uniform cost per call. The initial teacher
interface also converts results into examples
for the learner.

At 1× and 4×, paid CPU for joint reuse was
199.13% and 123.04% for stack, 640.76% and
215.96% for numbers, and 1969.54% and 551.95%
for text. Exact code sharing stayed below
ordinary service in every rotation on both
Python groups at 16×. Adding the learned plan
to it cost an extra 79.60% and 178.44% CPU.
Planning jointly beat the ordered learner by
2.48% CPU and 2.49% elapsed on stack. Neither
Python group cleared the planning threshold.

Registered at `7bcf61c7`. Checked all refits
and compared typed output digests from every
batch with a separate replay against the
original teacher, outside timing. See
`d28pw-frozen.json`, `d28pw-reference.json`,
`d28pw-results.json`, `launch/d28pwgrid.py`,
`launch/d28pwcell.py`, `launch/d28pwserve.py` and
`launch/d28pwscore.py` under
`checkpoints/learning-value-20261221/`.
2026-12-30 Pacific.

## Learning on the first batch saves CPU on numbers and fails a text replay

![Paid CPU by horizon and exact agreement across streams](../reports/learning-value-20261221/learn-from-the-first-batch.png)

**The demonstration cost is avoidable.** With
only the answers to ordinary requests, joint
reuse saved 21.45% CPU and 21.64% elapsed on
the long numerical workload. It saved at
least 21.11% on each clock in every rotation.
All numerical outputs matched on all streams.
The simpler ordered rule is competitive.
It saved 20.84% and 20.86%. Planning missed
the 2% target over that rule on both groups.

| Method | Group | CPU 1× | CPU 4× | CPU 16× | Elapsed 16× | Calls saved at 16× | Worst exact |
|---|---|---:|---:|---:|---:|---:|---:|
| Joint | Numbers | 113.60% | 84.98% | 78.55% | 78.36% | 28.20% | 100% |
| Earlier | Numbers | 109.85% | 84.79% | 79.16% | 79.14% | 28.20% | 100% |
| Screened | Numbers | 85.37% | 81.10% | 80.92% | 80.91% | 24.88% | 100% |
| Code | Numbers | 42.11% | 40.56% | 41.87% | 41.84% | — | 100% |
| Joint | Text | 210.75% | 113.82% | 88.69% | 88.29% | 24.88% | 97.22% |
| Earlier | Text | 207.24% | 112.29% | 88.92% | 88.45% | 22.11% | 97.22% |
| Screened | Text | 102.98% | 88.44% | 84.54% | 84.54% | 24.88% | 97.22% |
| Code | Text | 67.90% | 66.95% | 63.31% | 63.33% | — | 100% |

Times include fitting and delivery relative to
direct evaluation, using median clocks on the
primary stream. Worst exact is the smallest
share of programs matching every result on
any stream. All paid outputs on the timed
stream passed independent checks. Code sharing
saves internal steps. Adding learning to it
never saved the required 5% on both clocks.
The screened version saved 3.73% CPU and 3.25%
elapsed over prefix sharing for numbers at 16×
and cost extra time on text.

**The risk in trusting accidental equivalence.**
All learned text policies failed the same
additional replay. The first batch supported
predicting one result by squaring another.
The parent computes the bit length of the
squared byte length plus one. The target
squares the bit length of the squared character
length. Even with ASCII these disagree for a
single character. The learner returned 4
instead of 1. On that replay the error rate
was only 0.0395% of outputs. That still rules
out using this plan to replace calls. Agreement
on streams of common and wider symbols within
ASCII does not license extrapolation to Unicode.

For the numerical learner the screened fit
cut setup CPU from 0.039 s to 0.006 s and
saved time even at the short horizon. The
evidence is for these small Python inventories
and batch workloads. No synthesis or stack
speedup follows.

Registered at `5b8ce42d`. See
`checkpoints/learning-value-20261221/` for
`d28py-frozen.json`, `d28py-reference.json`,
`d28py-results.json`, `d28py-text-815219-checks.json`,
`launch/d28pygrid.py`, `launch/d28pycell.py`,
`launch/d28pyserve.py` and `launch/d28pyscore.py`.
2026-12-30 Pacific.

## Before challenging a shortcut with shorter inputs

Can the system discover a false shortcut
with a cheap intervention? The failed text
replay suggested truncation. A competing
explanation is simply buying more checks.
Use **both** the later Python programs
and the earlier independent inventory,
restricting both to integer and string
results. No code or path information in
selection. No claims beyond those types.

* Fit the screened joint rule from the
  first ordinary batch. For each proposed
  dependency check the original source and
  target on a shared extra panel. Keep only
  proposed edges that still agree on every
  value with no missing result. Charge all
  additional calls. Compare no panel,
  drawing ordinary examples from a fresh
  stream, and taking prefixes of the longest
  examples of the first batch. For prefixes
  cycle through lengths 1, 2, 4 and 8. Take
  16 checks per procedure in both cases.
  Compute the original full table for all
  checks. Do not fit again after removal.
* Use the same service distribution with
  fresh seeds 819201 through 819216.
  For every seed check agreement on a
  fresh stream four times the size of
  the former wide discovery workload.
  Separately shift to a narrower first
  batch of plain inputs with lengths
  8 to 16 and the old small alphabet,
  then the same varied workload. Exclude
  exact duplicates of either synthetic
  panel from the common scoring workload.
  Record how much was excluded. Report exact plans,
  erroneous outputs, and net calls
  including all screening. Include
  errors that arise only via a parent.
* Predict truncation will beat random
  checks on the shifted workloads. Require
  exact agreement in both conditions on
  the later inventories and net savings
  of at least 15% on both groups to
  time the rule. Require at least a
  50% drop in failed plans against
  random where errors occur to credit
  the intervention. Evaluate the older
  inventory separately to check how much
  depends on the programs, including
  refusal behavior. Fresh seeds test the
  method on new inputs, not new machines.
  No dev or test. Prefix `d28qa`.
  2026-12-30 Pacific.

## Short challenges solve the known problem and fail on other programs

![Exact plans after equal numbers of extra checks](../reports/learning-value-20261221/challenge-with-short-inputs.png)

**Do not time the prefix rule.** The later
text procedures passed on every stream using
short checks, even after changing the opening
batch. Yet under that same change **every**
numerical plan with prefix checks still
contained a mistake. The earlier library
exposes the problem even within text.

| First batch | Inventory | No checks | Random | Short | Output error with short | Net calls saved with short |
|---|---|---:|---:|---:|---:|---:|
| Ordinary | Later numbers | 100% | 100% | 100% | 0% | 27.15% |
| Ordinary | Later text | 68.75% | 68.75% | 100% | 0% | 23.59% |
| Ordinary | Earlier numbers | 100% | 100% | 100% | 0% | 51.14% |
| Ordinary | Earlier text | 100% | 100% | 100% | 0% | 35.27% |
| Narrow | Later numbers | 0% | 81.25% | 0% | 1.1473% | 25.21% |
| Narrow | Later text | 0% | 0% | 100% | 0% | 20.53% |
| Narrow | Earlier numbers | 0% | 81.25% | 0% | 0.1885% | 50.24% |
| Narrow | Earlier text | 0% | 100% | 0% | 0.2436% | 34.57% |

* The first three percentages score **entire
  plans**. Charge the first batch, extra panel
  and any fallback. Savings on broken plans
  illustrate exposure to mistakes. Views of
  the same programs under new seeds measure
  sensitivity to the first batch. The two
  libraries share input operations, though
  0% of the later paths match earlier paths
  exactly within these result types.
* A repeated string can seem invertible by
  keeping each distinct character once, until
  a number already has a repeated digit.
  Prefixes of small arguments do little to
  test that. In the narrow start, errors
  inherited from other calls reached 0.5013%
  of all later numerical outputs. On earlier
  numbers, 0.0605% of predictions returned a
  value where the interface refused, including
  integers beyond its range. Count those too.
  Random checks left 0.0274% and 0.0098%
  output error on the respective numerical
  inventories.
* Removed direct overlaps with either panel
  in both conditions from the common scoring
  requests, 0.05% on numbers and 0.10% on
  text. Verified the full tables against the
  independent teacher, the screened fit and
  the pruning decisions. No dev or test.
  Registered at `2c719902`. See
  `checkpoints/learning-value-20261221/`,
  `d28qa-frozen.json`, `d28qa-results.json`,
  `launch/d28qagrid.py`, `launch/d28qascore.py`.
  2026-12-30 Pacific.

## Before choosing challenges from mistakes of other programs

Can the learner teach itself which checks to
run? Use proposals on the **earlier** inventory
from the previous comparison. No later programs
or test outputs in learning. This studies
transfer from failures of inferred relationships
between programs, analogous to [learning
challenges for individual functions](traced-identifying-a-changed-machine.md#old-response-tables-teach-challenges-on-a-different-machine).

* For each input domain take the union of the
  proposed dependencies before extra checks.
  Include each distinct parent, transformation
  and target once. Build a fixed menu of
  ordinary and wider inputs with independent,
  alternating and constant forms. Cross lengths
  1, 2, 4, 8, 16 and 32 with both alphabets
  and all forms. Include several fresh draws.
  Use seed 822531. Preserve only distinct
  inputs. Keep track of the cost of collecting
  all answers. For each proposed link mark which
  inputs refute it or yield a refusal. Choose
  the input that rejects the most remaining
  links greedily, break ties by seeded order.
  When none remain, fill from the same order.
  Freeze orders before looking at answers from
  later programs. No later source code in
  selection. Check that no complete path from
  training is in the later inventory.
* Test on the later inventory and new service
  streams, seeds 822601 through 822616. Use
  both ordinary and narrow starts as before.
  Compare the same random order without
  learning, a design spanning short to long
  inputs and both alphabets and forms, and
  prioritizing large absolute values at the
  minimum and maximum lengths. All choose
  from the same menu. Use 1, 4 and 16 extra
  examples per procedure with the previous
  first-batch learner. Use eight tie orders.
  Exclude direct menu overlaps in the scored
  stream. Check against direct answers including
  refusals. Show savings after charging the
  previous programs' menu calls separately
  from the marginal job. No timing claim.
* Predict the learned tests reach more exact
  plans than uniform ordering under shift.
  For further learning require an average
  lift over random of at least 15 points
  and over the designed panel of at least
  5 points on the shifted condition at
  four checks, averaging domains equally.
  Before timing require 100% agreement on
  ordinary and shifted workloads in both
  domains with 16 checks and at least 15%
  fewer calls per job. No dev or test.
  Prefix `d28qb`. 2026-12-30 Pacific.

## Earlier failures teach a numerical check that misses text mistakes

![Accuracy of every proposed shortcut under input shift](../reports/learning-value-20261221/select-challenges-from-past-mistakes.png)

**Keep the information about past errors.
It leaves a blind spot.** On the shifted
workload, using four checks chosen from
old failures yielded 62.50% fully correct
plans against 12.50% with random checks
and 56.25% with the design spanning lengths,
alphabets and forms. This meets both targets
for another study. The gain comes entirely
from numbers. The learned policy failed the
target for timing.

| With a narrow first batch | Numbers at 4 | Text at 4 | Mean at 1 | Mean at 4 | Mean at 16 | Net calls saved at 16 |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0% | 25.00% | 0% | 12.50% | 81.25% | 22.22% |
| Learn from earlier failures | 100% | 25.00% | 50.00% | 62.50% | 93.75% | 22.01% |
| Vary length, values and pattern | 12.50% | 100% | 56.25% | 56.25% | 93.75% | 21.95% |
| Extreme magnitudes at length limits | 0% | 62.50% | 0% | 31.25% | 100% | 21.84% |

* Report the mean over tie orders and
  starting batches with equal weight for
  numbers and text. At the larger budget
  with an ordinary start, exact rates were
  98.05%, 98.05%, 100% and 100% respectively.
  On shifted workloads the last method saved
  23.16% of numerical and 20.52% of text
  calls. The last column includes checking
  **new** programs. Charging the historical
  menu once per job cut the learner's saving
  from 22.01% to 10.55%, even before pricing
  previous proposals. Historical menu collection
  and selection took 0.038 CPU seconds on
  numbers and 0.019 on text.
* Candidate checks ruled out 8.16% of distinct
  earlier numerical relationships and 1.59%
  of earlier text relationships. In each case
  the first learned challenge covered 100%
  of those rejections. On numbers all ties
  resolved to the same input, a singleton of
  magnitude 223. On text none selected a
  singleton first. After the first check
  the criterion supplied no more guidance.
  A previously unseen type of failure matters
  even when all prior failures are covered.
* Confirmed every rejection set, greedy
  maximum, decision, full answer and refusal.
  The libraries have no common full paths
  within these output types. Dropped menu
  overlaps on 0.37% of numerical requests and
  0.58% of text requests. Registration
  `e595dd4f`. Evidence in
  `checkpoints/learning-value-20261221/`,
  `d28qb-orders.json`, `d28qb-frozen.json`,
  `d28qb-results.json`, `launch/d28qbgrid.py`,
  `launch/d28qbapply.py`, `launch/d28qbscore.py`.
  2026-12-30 Pacific.

## Before reserving checks for errors that have never occurred

Old failures and systematic variety helped on
opposite domains. Test the simplest combination.
Spend the first challenge on the most old
errors, then cover the input space as if there
had been no history. The competing explanation
is that the old failure taught a simple check
that can be designed by hand in either domain.

* Reuse the frozen checks and policies from
  above. Add the combined order (skip repeats).
  Also start with the design order's short
  to long sequence of lengths, choosing unused
  inputs with the largest absolute symbol at
  that length. Break ties by the same random
  order. Include the extreme policy alone,
  unmodified design, random and learned checks.
  Compare 1, 4 and 16 extra checks per program.
* Use fresh starts and service streams, seeds
  825001 through 825016. Keep the ordinary
  and narrow starts. Add a third condition with
  only constant or alternating inputs in the
  first batch, otherwise drawn from the full
  service distribution. The rest is unchanged.
  Score on later Python programs as before.
  Include cost in calls both with the learned
  order available and charging old tests once.
* Transfer the **same numerical questions**
  to the later stack inventory. Preserve the
  types and the refusal behavior of its teacher.
  Test with the same starts and fresh requests
  through one wide discovery workload. Measure
  mistakes and the share of calls that can be
  saved with the additional checks. Offline
  simulation suffices if predictions and
  fallbacks are replayed. No timing comparison
  across machines.
* Primary is the narrow start at four checks.
  Expect full agreement on both Python groups
  for the combination. Credit learning only
  for a further five points of exact plans
  over the best systematic alternative across
  the changed starts. Timing requires every
  output correct across all Python conditions
  at 16 checks and at least 15% net calls saved
  on each with the order available. Prefer
  the systematic rule when tied. For stack
  expect lower available savings and imperfect
  transfer. Evaluate separately. No dev or
  test. Prefix `d28qc`. 2026-12-30 Pacific.

## One learned check and a reserve for novel failures work together on Python

![A combined check compared to fixed designs on Python and stack](../reports/learning-value-20261221/reserve-tests-for-new-errors.png)

**At a low allowance use the old failures
first, then vary the inputs.** On Python with
four checks the combination protected 100%
of plans, against 78.13% for the best systematic
control averaged over narrow and patterned
starts. On narrow starts alone the comparison
was 100% against 56.25%. Both individual Python
groups reached 100% with the combination.
At 16 checks, prefer varying lengths and
trying large symbols. It achieved the same
agreement without paying for earlier programs.

| Four checks on Python | Ordinary | Narrow | Patterned | Narrow at 16 checks |
|---|---:|---:|---:|---:|
| Random order | 90.63% | 12.50% | 92.97% | 81.25% |
| Earlier failures | 90.63% | 62.50% | 92.97% | 93.75% |
| Vary all inputs | 100% | 56.25% | 100% | 93.75% |
| Extreme magnitudes at length limits | 95.31% | 31.25% | 96.48% | 100% |
| Largest magnitudes at varied lengths | 100% | 50.00% | 100% | 100% |
| First learned check then vary inputs | 100% | 100% | 100% | 100% |

* Report exact plans, giving equal weight
  to domains, openings and tie orders.
  Exclude menu overlaps on 0.38% of number,
  0.61% of text and 0.31% of stack requests.
  Replaying a fixed panel on different opening
  batches cannot establish that it will
  transfer to a new kind of program.
* With the previous order available, the
  combination at four checks saved 24.88%,
  22.13% and 25.57% of calls respectively.
  Charging historical menu calls once reduced
  these to 13.42%, 10.66% and 14.10%. At
  16 checks, the systematic rule with varied
  lengths saved at least 20.52% on each
  Python group in each condition.
* **Do not use these shortcuts on stack.**
  With the same numerical checks as Python,
  the four-check combination protected 56.25%,
  12.50% and 0% of complete plans respectively.
  Even with the order available the corresponding
  call savings were only 5.71%, 7.39% and
  8.39%. A patterned opening can make an
  absolute value look like the correct
  computation. The errors include ordinary
  wrong values. Checked the frozen choices and
  outputs including fallback, using full teacher
  tables for the stack replay.
* Registered at `7e1cc741`. See
  `checkpoints/learning-value-20261221/`,
  `d28qc-orders.json`, `d28qc-frozen.json`,
  `d28qc-results.json`, `launch/d28qcapply.py`
  and `launch/d28qcscore.py`. No synthesis
  or timing claim. 2026-12-30 Pacific.

## Before timing challenged replacements

Do the extra checks leave the benefit of
learning during service intact? Use the later
Python groups with a narrow opening followed
by the ordinary distribution to stress the
risk that checking addresses. Time both the
systematic and learned options, using the
first frozen tie order and the exact same
service requests.

* Use the [batch timing protocol](#before-learning-from-answers-the-caller-already-needs),
  seeds 828117 for timing and 828118 and
  828119 for new opening batches and checks
  through the middle horizon. Include
  discovery, preparation, challenge calls,
  pruning and fallback. Use all incoming
  requests, including coincidental overlaps.
  Report the frequency of those overlaps.
  Include older menu costs separately for
  the learned option by repeating the question
  selection on the stored previous proposals.
  No assumption about how often a panel will
  be useful.
* Compare direct service, identical code
  prefixes, screened fits alone, four combined
  checks, and 16 checks at varied lengths
  with the largest symbol magnitude. Try the
  two challenged fits with code access too.
  A usable rule requires agreement with every
  teacher reply on all streams, at least 10%
  lower median CPU and elapsed than direct
  service at the long horizon, and a saving
  in every rotation. Credit learning the
  tests separately only at 5% lower cost on
  both clocks against the systematic method,
  including the cost of the prior menu.
  For code access keep the earlier 5% hurdle
  over prefix sharing. Prefer systematic
  checks in a tie.
* I expect systematic checks to leave at
  least 10% on both Python jobs and the
  code control to remain hard to beat.
  If either group fails a check, retain the
  failure and make no speed claim on the
  affected method there. No stack timing,
  dev or test. Prefix `d28qe`.
  2026-12-30 Pacific.

## Systematic checks preserve the savings on longer jobs

![Cost of identifying and checking shared answers](../reports/learning-value-20261221/pay-for-challenging-shortcuts.png)

**When only the answers are available, learn
from the first batch and challenge the plan.**
On the long workload, using large symbols at
varied lengths saved 16.18% CPU and 16.17%
elapsed on numbers and 11.76% on both clocks
for text. These methods passed every output
check, including refusals. The unchecked fit
made errors on both groups.

| Method | CPU 1× | CPU 4× | CPU 16× | Elapsed 16× | Net calls saved at 16× |
|---|---:|---:|---:|---:|---:|
| Numbers, systematic | 89.57% | 84.84% | 83.82% | 83.83% | 19.85% |
| Numbers, learned panel on hand | 88.67% | 84.79% | 83.56% | 83.71% | 19.89% |
| Numbers, code prefixes | 41.04% | 40.32% | 41.55% | 41.56% | — |
| Text, systematic | 108.42% | 96.31% | 88.24% | 88.24% | 19.29% |
| Text, learned panel on hand | 105.32% | 93.51% | 87.72% | 87.72% | 19.34% |
| Text, code prefixes | 66.78% | 67.70% | 64.00% | 64.02% | — |

* These are ratios of medians to direct
  service. Systematic checks saved at least
  15.79% on numbers and 11.33% on text in
  every long rotation on both clocks. Checks
  include paying the original calls on the
  first batch and challenge inputs. Direct
  overlap of challenge and service inputs was
  at most 0.106% in any stream. Without
  challenges, 2.79% of numerical answers and
  0.0314% of text answers were wrong in
  the timed run.
* The learned panel uses a historical failure
  then a range of tests. Rebuilding it from old
  proposals raised long CPU to 85.79% on numbers
  and 91.08% on text. Relative to systematic
  checks, CPU rose 2.36% and 3.22%. Both chose
  the **same** dependencies on the timed stream.
  Counted evaluating the old menu and choosing
  the tests. The older practice itself was
  available to both.
* With code access the systematic version saved
  7.07% on both clocks over prefix sharing for
  numbers, clearing the nominal target. Yet with
  the same dependencies, using the learned panel
  on hand cost 0.49% more CPU than prefix sharing.
  Even deployment alone took 0.724 s and 0.784 s
  CPU for those identical plans. Repeat before
  trusting the difference. Neither panel cleared
  the code target on text.
* Verified every timed output against an
  independent replay and checked the new fits
  on additional streams. The workloads are bounded. An untested
  request can still produce a wrong answer.
  Registration `a7af3687`. See
  `checkpoints/learning-value-20261221/`,
  `d28qe-frozen.json`, `d28qe-reference.json`,
  `d28qe-results.json`, `launch/d28qecell.py`,
  `launch/d28qegrid.py`, `launch/d28qescore.py`.
  2026-12-30 Pacific.

## Before replaying with a reusable learner

Keep a small Python interface that learns
one-step transformations of other services
and short compositions from the original input.
Offer the varied-length challenge selector
independently of either workload. Require
integer or string predictions and retry
unavailable answers on their own procedures.
The caller supplies example inputs, programs
as opaque callables, and the contract for
unavailable outputs.

* With the same first batch, verify each
  original and challenged decision against
  the existing systematic checks. Test the
  minimum number of required direct calls on
  small graphs including cycles. Challenge
  selection must recover the systematic panel
  with ties in the given order. Check all
  service outputs and refusals against direct
  calls and the original teacher. Also recover
  the wrong decisions of unchecked plans where
  the readouts have enough evidence.
* Reproduce the long horizon with the same
  fixed panel and input stream. Repeat with
  two additional independent seeds, 828220
  and 828221, through the middle horizon.
  Compare direct execution, exact prefix
  sharing, and applying the public learner to
  each. Use separate warm processes in six
  rotating and reversed orders, charging
  challenge selection from its prepared input
  menu, learning, all delivered outputs and
  fallback. Compare medians and all rotations.
* I expect at least 10% on both clocks over
  direct on numbers and at least 5% on text.
  Require exact agreement on every stream
  and savings on both clocks in every long
  rotation. Require 5% on both clocks with
  no losses across rotations before crediting
  learning on top of code sharing. No new
  solver, dev or test. Prefix `d28qf`.
  2026-12-30 Pacific.

## The public learner saves time when the caller can see only answers

![Service CPU and elapsed including fitting and challenges](../reports/learning-value-20261221/reuse-answers-in-batches.png)

**Use checked shortcuts on these Python workloads
when the implementation is hidden.** Against
direct service, the [public learner](../experiments/shared_answers.py)
saved **16.65% CPU and 16.63% elapsed** on
numbers and **12.19% and 12.17%** on text at
the long horizon. Even the least favorable
rotation saved 14.96% and 9.80% or more on
the respective groups. Agreement was 100% on
the original stream and all fresh replays.

| Group and method | CPU 1× | CPU 4× | CPU 16× | Elapsed 16× |
|---|---:|---:|---:|---:|
| Numbers, learned | 89.44% | 86.68% | 83.35% | 83.37% |
| Numbers, code prefixes | 40.81% | 41.41% | 41.32% | 41.35% |
| Numbers, both | 42.63% | 40.42% | 40.34% | 40.37% |
| Text, learned | 98.62% | 90.12% | 87.81% | 87.83% |
| Text, code prefixes | 67.49% | 65.33% | 64.39% | 64.41% |
| Text, both | 72.15% | 66.00% | 65.06% | 65.09% |

* Ratios of median times to calling every
  program. The long direct jobs took 1.959
  and 0.501 CPU seconds respectively. Include
  selecting challenges from a prepared menu,
  obtaining answers, learning and executing the
  plan with all fallbacks. Net calls avoided
  were 19.85% and 19.29%. Direct overlap between
  challenges and served requests was below
  0.03% in every stream.
* When source is available, **share exact
  prefixes first**. The extra gain over code
  sharing failed to replicate. On numbers it
  fell from 7.07% to 2.37% on both clocks
  and at least one rotation lost time.
  On text adding the learner cost 1.05%
  more on both clocks.
* Recovered both the mistaken screening-only
  rules and the challenged plans. The original
  stream matched the previous replay in every
  batch. Checked the fresh streams against the
  independent teacher. The [tests](../tests/test_shared_answers.py)
  compare root selection to exhaustive search
  and exercise the fallback path. Initial test
  expectations for round-robin order and the
  order of independent calls were corrected.
  [Runnable example](../docs/GUIDE.md#learn-shortcuts-for-a-batch-of-answers).
* The rules are empirical. A program may
  return a different answer or refuse outside
  the checked workload. The two groups are
  functions discovered by search, served on
  batches of common inputs. No stack solve-rate
  or timing claim. Registration `c2e84172`,
  implementation `e91d2741`. Evidence in
  `checkpoints/learning-value-20261221/`,
  `d28qf-frozen.json`, `d28qf-reference.json`,
  `d28qf-results.json`, `launch/d28qfcell.py`,
  `launch/d28qfgrid.py` and `launch/d28qfscore.py`.
  2026-12-30 Pacific.
