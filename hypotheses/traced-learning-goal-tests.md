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

## A good guess at the last step rarely rescues a miss

**Stop the fixed unary menu.** On tune, the union of all
menus recovers only 0.34 percentage points at each cap,
even picking the best answer per request using grades.
The original 10k and 50k searches leave 12.71% and 9.97%
unanswered. At 10k the union returns some new program on
1.03%, so even a fit is hard to find. At 50k the share is
0.34%. These are changes as a share of all requests.

| Last operations to try | Extra allowance | 10k | 4+ | 50k | 4+ |
|---|---:|---:|---:|---:|---:|
| None | — | 71.48% | 59.29% | 73.88% | 64.60% |
| Four predicted | 10% | 71.48% | 59.29% | 73.88% | 64.60% |
| Four by frequency | 10% | 71.48% | 59.29% | 73.88% | 64.60% |
| Four by price | 10% | 71.48% | 59.29% | 74.23% | 65.49% |
| Four shuffled | 10% | 71.48% | 59.29% | 74.23% | 65.49% |
| Four predicted | 25% | 71.82% | 60.18% | 73.88% | 64.60% |
| Four by price | 25% | 71.82% | 60.18% | 74.23% | 65.49% |

With four guesses and an extra 10%, all unanswered
requests receive tests. Among those, 89.19% and
82.76% exhaust the allowance. At 10k the original
question's prediction adds 0.69% submissions, all
wrong. At 50k it adds none. Total CPU rises 5.4%
and 3.2%, elapsed 4.0% and 1.0%, excluding learning
the extra predictor. Verified the original answers,
charges, disabled control and independent grading. See
`launch/{goaltest.py,goal-tests-gt.sh,goaldiag.py}`,
`gt{10,50}-proof.json`, `audit-gt*.json` and
`gt-flow.json`. 2026-12-26 Pacific.

### Are the missed questions like the examples used for learning?

Before implementing binary menus, check the earlier
45.51% estimate on the relevant tail. Use ordinary
search on tune at 10% and 25% larger limits as the
controls for both these tests and the [per-operand
prediction](traced-learning-where-to-use-values.md).
Also examine 50k and 500k to look for answers unavailable
at 10k and 50k respectively. Keep the exact teacher,
vocabulary, inputs and procedure. No changes to training.

For each initially unanswered request examine successful
longer searches, counting only the first success on
the budget grid. Parse both raw actions and the
expansion of learned functions. Classify the final
operation as unary, binary with a literal, read or
identical operands, or other. Also count wrong answers
and distinguish replacing an initial error from filling
a miss. I expect fewer than one point from recovered
solutions of the second kind at 50k. If they contribute
less than one point at both budgets even before predicting
the ending, retire binary follow-up here. Otherwise check
if the relevant operands were affordable at the original
budget. This is a diagnostic of the routes found, not
an upper bound on other routes. No tuning on dev.
Prefix `gmore` in the same directory.

## Cheap binary endings are rare among recovered misses

**Skip the binary menu.** The early estimate of 45.51%
was among solved training paths. On tune, binary endings
with an easily available argument account for 25.00% and
16.67% of recovered misses at the two budgets. On the
scale that matters for a solve gain that is only **0.34
points** at each. These are different search populations,
so treat this as an opportunity check.

| Original cap | More ordinary search | Solve | 4+ | Wrong | Filled a miss | Corrected an error |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 10% | 71.48% | 59.29% | 16.15% | 0.00% | 0.00% |
| 10k | 25% | 71.82% | 60.18% | 15.81% | 0.00% | 0.34% |
| 10k | 400% | 73.88% | 64.60% | 16.15% | 1.37% | 1.03% |
| 50k | 10% | 74.23% | 65.49% | 16.49% | 0.34% | 0.00% |
| 50k | 25% | 74.57% | 66.37% | 16.15% | 0.34% | 0.34% |
| 50k | 900% | 76.29% | 70.80% | 17.87% | 2.06% | 0.34% |

All percentages in the last five columns refer to the
whole corresponding split, with 4+ restricted to longer
requests. No original correct answer was lost. At 50k,
25% more ordinary search beats any of the [per-operand
menus](traced-learning-where-to-use-values.md#most-predicted-consumers-see-complete-operands-but-solve-little)
with the same extra allowance. It costs 9.1% more CPU
and 7.3% more elapsed than the original. At 10k a
corrected error, unreachable by a miss-only rule,
accounts for that control's entire gain.

Taking the first correct recovery at any larger
limit, unary endings contribute 1.03 points at
each cap. Their operands have lower nominal price
than the last layer reached at the old limit. This
does not guarantee they were available on the chart.
Binary endings pass that price check only at 50k.
Expanding the learned function bodies preserves
the category totals. This is a small diagnostic and
other correct programs may exist. See
`launch/{gmore.py,late-hits-gmore.sh}`, `gmore-flow.json`
and `audit-gmore.json`. 2026-12-26 Pacific.
