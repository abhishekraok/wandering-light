# When does an expensive early search pay for itself?

## Before pooling the search budget

A learner may need an expensive discovery
before any cheap question can teach it.
[Removing type hints and simple lessons](traced-learning-from-call-counts.md#an-expensive-lesson-can-lower-total-work)
gave such a case. A uniform limit on work
left the learner stuck. Increasing the limit
tenfold actually reduced the work consumed
as the learner recovered the meanings of
most calls. Was the benefit mainly that
the learner answered harder questions, or
did those answers remove work from the
remaining search?

### An intervention on what the next search can use

* Keep only multi-call profiles with no
  signatures or wiring. Give each learner a
  pool of 1k applications per eligible
  program in total, including incomplete
  attempts. Search short programs first.
  Keep the same rule for asking about further
  examples on unresolved profiles. Give
  each program a local limit of 10k until
  10% of the pool is spent, then 1k. Keep the
  larger allowance for the last question
  started within that first 10%. Also test
  0%, 1%, 5%, 20% and 100%.
* Repeat with **the same early lessons** but
  withhold the resulting restrictions from
  later searches. Still propagate all the
  completed evidence for final recognition.
  Also run with no access to earlier results
  during any search, always allowing up to
  10k. Verify the book of choices, work and
  accepted answers across the common prefix.
  Keep all strategies within the pool.
* Use the original order within each length
  and repeat after shuffling ties with seeds
  894191 and 894192. Pool exclusions, report
  variation across orders. Verify choices on
  every successful search after freezing. Use
  the same held-out training sources for name
  recovery, with all calls and whole profiles
  scored even when a lesson was skipped. Track
  CPU separately. No dev or locked test.
* Predict that giving the early 10% a larger
  allowance recovers at least 85% of excluded
  calls, with at least ten percentage points
  due to using these answers in later searches.
  Seek lower total application counts than
  uniform 1k. If the learner needs more
  expensive lessons, examine how to choose
  them. Prefix `d28jx`. 2026-12-29 Pacific.
