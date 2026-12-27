# Can a few computations together predict the answer?

## Before fitting combinations from examples

[Predicting continuations](traced-learning-predictive-state.md)
allows a learner to combine several quantities
that individually lose information. Can it do
this inside an ordinary search? The
[constant correction](traced-learning-analogies.md#adjustment-missed-every-unanswered-request)
and [combining branches](traced-combining-partial-solutions.md)
had little room. A correct answer might instead
be a simple mixture of two intermediate results
already in the chart. Try the idea of
[combining symbolic expressions by regression](https://www.gptips.org/faq)
with exact integer constraints and sparse solutions.
No interpretation of a particular task.

* Keep the ungraded 25k practice policy and
  the [same tune searches](traced-learning-analogies.md#adjustment-missed-every-unanswered-request)
  at 10k and 100k, with 10% joins. When the
  requested output is a varying integer, collect
  varying integer columns on **all** shown examples,
  including pending proposals evaluated after search.
  Keep the first path per column. Confirm programs
  and normal charges against the archived searches.
  Report extra executions. Any incomplete scan
  invalidates that ceiling.
* Fit y = a f + b g + c from these columns and
  the shown answers. Subtract the first row and
  match residuals by index. Allow integer coefficients
  from −3 through 3, at least one nonzero and any
  integer offset. Distinguish the case with only
  one column. Keep the cheapest 64 distinct proposals
  per request and family, using chart cost plus
  the cost of expressing signs, scales and offsets.
  Expand each one to an actual stack program and
  replay. Show individual contributions from
  addition and subtraction, scaling and offsets.
* Freeze proposals before grading. Compare returning
  the cheapest only when the original search has
  no answer against choosing perfectly among the
  proposals on misses. Measure potential repairs on
  incorrect submissions separately. My prediction
  is that combining two columns adds more than just
  adjusting one, with many accidental fits. Pursue
  a learned prior from earlier successful searches
  only for at least one point available overall on
  unanswered tasks, two on 4+, or three including
  wrong answers at either budget. Include all
  fitting and execution costs before comparing the
  system with more search. These screens alone
  cannot demonstrate a compute gain. Prefix `spa`.
  2026-12-27 Pacific.

## Combining partial answers only offered repairs

**No recovery of unanswered tasks at either budget.**
Among wrong submissions, perfect selection could
repair 2.75% of all requests. This missed the 3 point
screen. More elaborate mixtures did little. Every
potential repair with two columns was also available
using a plain sum or difference.

| Tune limit | Original solve | Alternative fits visible examples | Extra wrong if used on unanswered | Perfect selection on unanswered | Perfect repairs overall | Perfect repairs at 4+ |
|---|---:|---:|---:|---:|---:|---:|
| 10k | 67.70% | 41.58% | 1.72% | 0.00% | 2.75% | 2.65% |
| 100k | 72.16% | 43.30% | 0.69% | 0.00% | 2.75% | 2.65% |

The percentages for extra wrong answers and
repairs use **all** requests in the indicated
group. On both budgets a single column could
repair 0.69%, two columns 2.41%, and using
two contributed 2.06 points over one alone.
Shifts added 0.00 unique points. Choosing
the cheapest alternative whenever possible
would lose previously correct answers on
6.19% and 7.90% respectively, before any gains.

The observer reproduced every original decision
and search charge and completed every scan.
Finishing pending proposals required an extra
22.13% and 21.33% of original executions. The
reported ceilings cover the kept alternatives,
which passed shown replay in 100.00% of cases.
They exclude the cost of fitting and deciding.
No follow-up on this selector.

The synthetic exhaustive check first disagreed
on ordering of same-sign operands in the result
records. Canonicalized by column index before
comparison. Direct enumeration and replay then
passed. See `spa-testcore.log`, `spa-testcore2.log`,
`launch/columns.py`, `launch/columns-src/experiments/traced_fragments/search.cpp`,
`launch/spatest.py`, `launch/spa.py`,
`launch/spacheck.py`, `spa-test.log`,
`spa-search.log`, `spa-offers.json`,
`spa-check.log` and `spa-grade.json`.
2026-12-27 Pacific.
