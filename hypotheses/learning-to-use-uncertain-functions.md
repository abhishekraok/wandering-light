# How can search use partial knowledge of a function?

## Before dividing a forecast among plausible implementations

With just a few tests the learner can
[recover many programs](learning-what-to-ask-once.md#confirming-guessed-functions-improves-search-on-the-stack).
Usually we pool the predicted use of
unidentified names and share it equally
among unused primitives. But a test that
fails to identify a function can still
rule out many choices. And a forecast of
a call to an unavailable template may
help with its components.

* Freeze the mandatory confirmation policy
  and its 2k applications per request. Reuse
  its exact stream of tests, votes and costs.
  Fit no new weights. Keep all original
  operations, features, libraries, rounding
  and 10k and 100k search limits. Use each
  request as it arrives. Keep later requests,
  name keys and grades hidden until answers
  are fixed.
* Reproduce the ordinary confirmed policy.
  Compare to binding every unique lead,
  including tentative ones. Keep the same
  set of executable templates for all rules
  that use tentative answers. If a name is
  unresolved, spread its predicted use
  uniformly among implementations with its
  input signature. For a name with tied
  positive support try spreading its use
  over just those tied leaders. In both
  cases send the mass with no observed
  signature to the ordinary unused pool.
  Allow aliases.
* Primary rule uses the leaders and, if
  a blocked template is predicted, divides
  its mass equally between the distinct
  names it mentions before spreading their
  mass. Compare to omitting that step, to
  using signatures alone without it and to
  doing it with signatures alone. Charge
  every executed operation in search.
* Expect a 0.5-point gain over confirmed
  search at 100k and a positive stream-paired
  95% lower bound over both ordinary controls,
  no loss on 4+, no more than 0.5 points
  more wrong and no growth in executions.
  Compare at 10k and in early and late
  requests. Also include full identification,
  verified practice and fixed search. Prefer
  the simpler rule if it passes too. Credit
  an ingredient only with a positive paired
  lower bound over its removal. Check price
  calculations, charges and every submission
  independently. No timing, dev or test.
  Prefix `d28vg`, 2026-12-30 Pacific.

## Even a tied vote improves stack synthesis

![Splitting probability while a name is unresolved](../reports/learning-value-20261221/using-tied-implementations.png)

**Use the simpler passing rule.** When
several implementations tie for the most
tests passed, divide the call's probability
among them. With no positive evidence,
use every compatible implementation. This
gained 0.52 points [0.13, 0.93] over waiting
for confirmation at 100k with 4.27% fewer
executions and 3.27% fewer attempts. The
gain was 1.12 points [0.42, 1.92] at 4+.
With 10k attempts the overall gain rose
to 0.89 points [0.42, 1.38].

| Treatment of unknown calls | 10k | 100k | 4+ at 100k | Wrong at 100k |
|---|---:|---:|---:|---:|
| Fixed search | 60.20% | 69.80% | 51.83% | 18.36% |
| Pool unless confirmed | 66.24% | 72.82% | 57.40% | 19.13% |
| Also bind unique guesses | 66.34% | 72.84% | 57.40% | 19.11% |
| Spread by signature | 66.60% | 72.87% | 57.63% | 19.42% |
| Spread among leaders | 67.14% | 73.34% | 58.52% | 19.03% |
| Signature and split templates | 66.70% | 72.87% | 57.58% | 19.37% |
| Leaders and split templates | 67.19% | 73.34% | 58.61% | 18.96% |
| Learn all names first | 69.05% | 74.78% | 60.07% | 18.05% |
| Verified, named practice | 70.87% | 75.74% | 61.52% | 17.29% |

* The primary combination passed at 100k.
  It gained 0.52 points [0.11, 0.94] over
  confirmation and 0.50 [0.10, 0.93] over
  also binding unique guesses. Splitting
  unavailable templates among their components
  added 0.00 [−0.11, 0.11]. Using the tied
  leaders added 0.47 [0.13, 0.84] over
  signatures without splitting templates.
* The simpler rule gained 0.48 points
  [0.03, 0.97] in the first half and 0.56
  [−0.07, 1.27] in the second at 100k
  relative to confirmation. Every partial
  learner used the same 5.73% of full
  identification work. These are separate
  caps on learning calls and search.
  Verification and feature costs remain
  outside these budgets.
* Reconstructed per-request votes, tested
  the prices against explicit probability
  matrices and regraded all submitted
  programs. Reproduced earlier controls.
  Paired by stream after averaging masking
  draws. Registration `a5e4512f`, 2026-12-30
  Pacific. No timing, dev or locked test.

In `checkpoints/learning-value-20261221/`
see `d28vg-answers.json`, `d28vg-checked.json`,
`d28vg-frozen.json`, `d28vg-merged-frozen.json`
and `d28vg-results.json`. Under `launch/` see
`d28vgasks.py`, `d28vggrid.py`, `d28vgproof.py`
and `d28vgscore.py`.

## Before using earlier savings to learn in Python

On [ordinary Python calls](learning-what-to-ask-once.md#spending-the-calls-on-python-search-beats-learning-names)
setting aside a quarter of the allowance for
identification lost to spending it all on
search. Yet easy answers leave a surplus.
Can the next request learn names out of
that surplus and still afford its usual search?

* Repeat the second Python workload in
  the same short streams. Each request
  earns 256 applications. Treat a call to a
  candidate and a call in search alike.
  Carry unused applications forward only
  within a stream. Reserve the full new
  allowance for search. Spend up to 64
  of the saved calls on learning before
  the current search. Give the rest of
  the balance to search too. If no test
  remains, release unused funds immediately.
* Use the original Python first unique
  commitment, predicted demand per cost,
  and the new distribution among leading
  choices. Compare to signatures alone for
  unassigned names after the same kind of
  learning, to learning with all the savings
  and to the earlier anonymous policy
  spending the entire balance on search.
  Also reproduce its independent 256 cap
  per request with no carry. Keep each
  learner responsible for its own savings.
* Check every budget, choice, price and
  returned program. Average masks and
  pair whole streams. Require 0.5 points
  more correct than spending the entire
  balance on search with positive paired
  95% lower bound on noisy lessons, no loss
  with clean lessons or at 4+, and a positive
  lower bound over the signature comparison
  to favor using ties. Report early and
  late effects. Exclude policy training,
  candidate scheduling and external checks
  from the application limit. No timing,
  stack dev or locked test. Prefix `d28vh`,
  2026-12-30 Pacific.

## Carry spare Python calls into search

![Savings buy longer searches on later requests](../reports/learning-value-20261221/carry-saved-calls-into-search.png)

**Put the surplus into the next search.**
With a fixed application allowance for a
stream, spending unused calls later improved
solves over a fresh cap per request. The gain
was 2.20 points [1.62, 2.81] on noisy lessons
and 1.97 [1.39, 2.60] on clean ones. Actual
usage increased. The policy still learns from
anonymous solutions and knows the type
signatures. Learning the names too did not
clear the screen.

| Savings rule | Noisy | Noisy 4+ | Spent | Clean | Clean 4+ | Spent |
|---|---:|---:|---:|---:|---:|---:|
| No carry | 36.70% | 5.70% | 70.09% | 37.71% | 6.89% | 69.54% |
| Carry into search | 38.90% | 7.89% | 93.12% | 39.68% | 8.97% | 93.16% |
| Learn up to 64, signatures | 38.87% | 8.17% | 94.11% | 39.65% | 9.16% | 93.79% |
| Learn up to 64, leaders | 38.79% | 8.22% | 94.03% | 39.70% | 9.25% | 93.75% |
| Learn with all savings | 36.91% | 6.92% | 96.24% | 38.16% | 8.06% | 95.90% |

* Compared with spending all savings on
  search, the primary learner changed noisy
  solves by −0.11 points [−0.64, 0.41] and
  clean by +0.02 [−0.71, 0.76]. Using ties
  added −0.07 [−0.32, 0.18] and +0.05
  [0.00, 0.16] to using signatures after
  the same kind of learning. On noisy lessons
  the primary learner trailed search in the
  first half, 37.99% to 38.45%, and led in
  the second, 39.60% to 39.35%.
* Recomputed the paid tests, function
  assignments and prices. Checked each
  prefix budget, independently ran all
  submitted answers and reproduced the
  no-carry answers and charges. The noisy
  learner spent 8.27% of its allowance on
  identification, the clean learner 8.44%.
  Intervals pair streams after averaging
  the teaching and tie-order draws. The
  Python renaming stayed fixed. This corrects
  the description of the draws in the plan.
  No timing, dev or locked test.
  Registered in `f349f571`, 2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`,
`d28vh-frozen.json`, `d28vh-results.json`,
`launch/d28vhgrid.py` and `launch/d28vhscore.py`.

## Before reproducing votes through the public planner

* Make every positive leader available to
  callers of `DemandLearner`, separate from
  the permanent choices. Let a planner
  distribute its probability over typed
  candidate sets and bind singletons. Keep
  the existing behavior of ordinary binding.
  In a tie the function still cannot appear
  in executable templates.
* Repeat the confirmed stack test trajectories
  with the public learner and feed only its
  leading guesses to the public planner.
  Require exact choices, calls, interruptions,
  templates and prices on every request before
  claiming reproduction. Reuse the frozen
  synthesis comparison. Include small tests
  for aliases, missing labels, ties and
  invalid options. No new timing, dev or
  locked test. Prefix `d28vi`, 2026-12-30
  Pacific.

## The public planner reproduces every vote and price

[Use `bind_candidates`](../docs/GUIDE.md#learn-a-planner-before-identifying-the-calls)
with the leading indices from
[`DemandLearner.leaders`](../docs/GUIDE.md#learn-the-functions-a-request-is-likely-to-use).
The learner uses only permanent choices as
premises. The planner can use tentative
ones to instantiate a template while it
continues to split a tied vote.

* Replayed the public learner with VM calls
  on every stack stream. The permanent
  choices, tied votes, tentative choices,
  test charges, interruptions, executable
  menus and prices on every request agreed
  100% with the archived experiment.
  Repeated both Python modes at both limits
  with 100% agreement on permanent choices
  and test bills.
* The code in `3703b091` includes a working
  example and tests of aliases, missing
  names, duplicate indices, invalid signatures
  and ties. Existing `bind` retains its
  earlier behavior. No new solve or timing
  estimate. Registered in `50586077`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`,
`d28vi-results.json`, `d28vi-python.json`,
`launch/d28vigrid.py`, `launch/d28vipy.py` and
`launch/d28vetrace.py`.
