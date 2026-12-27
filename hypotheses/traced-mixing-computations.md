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
