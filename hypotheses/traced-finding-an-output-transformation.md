# Can search recognize the right computation in different units?

## Before fitting an exact change of units

A column can miss every output and still
compute exactly the pattern the question
asks for. Instead of enumerating arithmetic
constants during search, fit a small final
transformation **to the work already done**.
[Linear scaling in symbolic regression](https://doi.org/10.1007/3-540-36599-0_7)
uses a related idea. Here require exact
agreement and emit an ordinary program
which must run from scratch. The earlier
[literal study](traced-literal-invention.md)
inserted proposed constants into the search.
A final transformation can apply to any
retained expression, including learned ones.

* Start with the 100k ordinary one-pass
  learner using selective verification, PCG,
  96 functions, 10% joins, separate fits with
  each scoring source excluded, and training
  tune separately. Replay blank submissions.
  Require the same decisions and work counters.
  Keep only columns completed in the existing
  chart, including those completed during
  backward search. Match each row in the order
  used by search. No new queries or actions
  in search. Compare also on blanks after
  reserving 10% for indexed questions on
  excluded training sources, retaining every
  submission of that solver.
* On integer goals, look for a varying z with
  y = (az + b) / c on every displayed example.
  Use reduced signed integers with positive c.
  Require exact division on all shown values.
  For flat list goals, also try the same
  transformation on every element, allowing a
  constant sequence before or after the result.
  Infer the fixed ends by agreement on all rows.
  Try enclosing a varying scalar as a singleton
  too. Include constant results as a separate
  literal control. Compile the transformation
  with ordinary integer division and ordinary
  stack operations, verifying each full answer.
* Require at least three distinct observed
  arguments to infer scale and offset together
  in the main rule. Report the opportunity with
  two as well. Rank by search cost plus twice
  the log cost of writing the parameters as
  signed binary integers and a fixed cost per
  added operation. Compare raw inputs alone,
  identity on values with fixed list ends,
  a single translation or multiplication,
  and unrestricted exact fitting. Include
  a looser ranking by chart cost alone. Freeze
  before consulting any hidden grade. Record
  unsupported questions and failures.
* Predict at least 0.50 percentage points of
  gains on excluded training requests, counting
  every request. Require the main rule to add
  at least 0.25 points beyond the indexed
  solver on that same scale, positive change
  on 4+, positive on tune beyond ordinary
  search and more correct than wrong additions
  to try timing. Credit retained computation
  only for gains beyond raw inputs. No dev
  or locked test. Prefix `d28gg` in the main
  checkout's `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
