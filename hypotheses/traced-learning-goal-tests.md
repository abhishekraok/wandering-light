# Can a program that loses information become a useful goal test?

## Before the first trial, 2026-12-25 Pacific

A previous [root filter](traced-open-search.md#delaying-execution-on-tune)
restricted which search results could be accepted immediately.
Here every existing solution still stands. After a miss, reuse
the pending computations as candidate inputs to a **learned
last operation**. For a task like predicting the sum of an
unknown list, a complete program for generating that list can
be hard to find. But the solver might already have seen it and
never tried summing it. This test uses operations that can
[lose information](traced-learning-join-keys.md#which-steps-lose-information)
without requiring any inverse procedure.

* From existing verified mining paths learn to predict the
  last action from the visible request. For binary operations
  allow one argument to be a read or a literal. Also allow
  duplicated arguments. Compare a marginal selection, an
  order from the ordinary action costs, a learned conditional
  selection and shuffled compatible actions. Use the same
  repertoire, initially excluding learned calls for label
  alignment. Test unary operations first. Never use the
  expected program, source ID or grade to predict a goal test.
* At an ordinary miss try a small menu on retained and delayed
  fragments of the first search. Sample widths 1, 4 and 16.
  Cache the result of each test on distinct first-example
  values. Reject misses before materializing a delayed column.
  Verify the full shown column before returning any program.
  Count every first-value cache miss and every full-column
  proposal against an extra 10% or 25% in attempts and include
  all latency. Log what was tested, the effective cost and
  the original outcome. Start with the corrected student
  on tune at 10k and 50k, lifted vocabulary, cached, lazy,
  10% handwritten joins. Keep original attempt budgets for
  the first pass. Include a disabled parity check.
* A point gained and positive 4+ at one cap with at most
  half a point lost at the other justifies reinvesting the
  timing difference. If unary falls short, consider binary
  only when the early path diagnostic shows a substantial
  opportunity from cheap known arguments. Compare to longer
  original search (25%, 50%, 100% more attempts and double
  further as necessary) and the first rung covering total
  CPU and elapsed including training and extra checks.
  Require a gain over unconditional, ordinary and shuffled
  orderings before attributing anything to learning the last
  operation. Confirm by source-paired comparisons on excluded
  training groups, rotate close timings, check independent
  replay, and register separately before any dev comparison.
  No locked test.

Local evidence under `checkpoints/learning-value-20261221/`
in the main checkout.

## Which last step does the question suggest?

Fit the [online estimator](traced-stream-statistics.md) to the
last base operation of each verified path in
[the inlined harvest](traced-learning-join-keys.md#which-steps-lose-information).
Check label recall with the predictor refitted outside each
source fold. The harvest is common across folds, so use these
results only as a diagnostic. In every column the denominator
includes paths with non-unary heads.

| Candidate unary endings | Overall | 4+ | After correction |
|---|---:|---:|---:|
| Most frequent | 4.77% | 9.44% | 5.23% |
| Highest prediction given the request | 23.41% | 29.87% | 13.73% |
| Four most frequent | 20.17% | 25.82% | 20.26% |
| Four by prediction | 35.34% | 45.09% | 28.10% |
| Sixteen by prediction | 39.77% | 48.75% | 34.64% |
| All unary heads | 43.47% | 53.95% | 39.22% |

A further 45.51% of paths overall and 27.55% at 4+ end
in a binary application with a read, literal or repeated
argument. That establishes an opportunity for the registered
follow-up. The label distribution after a miss could be
very different from this one. See `launch/goalfit.py`,
`goal.npz`, `goal.json` and `goal-fit.log`.
