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
