# Can programs learn to skip intermediate data structures?

## Before measuring how much work could disappear

[An expensive answer](traced-pricing-whole-attempts.md#charging-for-the-rest-of-the-solution-recovers-long-answers)
built a list only to count it. This is
the problem of [deforestation](https://homepages.inf.ed.ac.uk/wadler/topics/deforestation.html).
Could the learner discover how to pass
a request for a summary back through
the producer? For example, summing a
reversed list can use the sum before
the reversal. This is a change of
wiring, going beyond [changing operations
on fixed wires](traced-optimizing-whole-programs.md).
Start by looking for the opportunity on
other programs.

* Take all correct answers from the
  ordinary 100k one-pass deployment on
  excluded training sources. For a second
  view use the measured-cost learner at
  200k with order zero, on those same
  sources. Keep the motivating length-cost
  run on training tune entirely separate.
  Do not fit or choose using tune, dev
  or the locked test.
* Unpack the calls while retaining exact
  input copies, nesting and shared uses.
  Identify base operations that make an
  integer from a list on the shown examples.
  Mark each such operation that takes a
  computed list and the computation that
  supplied it directly. Exclude plain
  reads. Focus on unary consumers. Compare
  with allowing other inputs. Count each
  operation only once. Measure the union
  of those charges in the original emitted
  program by replay with held-out training
  inputs. Check the original output, total
  fuel and code. The union is optimistic,
  since removing those operations might
  need other computation and some values
  may have additional uses.
* Report the share of solved programs
  reached, the fuel share, and the share of
  CPU spent in **whole programs** containing
  those calls. Time the regular interpreter
  separately. Expect at least 5% of all
  execution fuel in unary opportunities.
  Try learning summary rules if at least 3%
  of total fuel is reached on the ordinary
  solutions, or 10% of total CPU sits in the
  affected programs on both training runs.
  No timing of solver search here. Prefix
  `d28it` under `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.
