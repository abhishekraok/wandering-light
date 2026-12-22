# Can a learned computation be reused with different inputs?

## Before constructing the graph, 2026-12-21 Pacific

Replaying [complete programs](traced-search-then-train.md)
requires their old calling convention. [Rare functions](traced-retrieving-rare-functions.md)
can bind to any compatible value but must compete in
the main search. Try a middle ground. Keep the expressions
from successful searches as a **shared graph**. An expression
depends on its inputs, not their old stack position. Bind
them to new arguments and compute common subexpressions
once. A small extension allows a fresh computed value to
fill an argument. This is related to [program
sketches](https://proceedings.mlr.press/v97/nye19a.html),
with the structure supplied by previously verified searches.

* Extract the compressed expression trees from the verified
  training paths of the corrected learner. Keep the student's
  vocabulary and the order of children when expanding calls.
  Replace each input read by a variable, preserving repeated
  reads of the same input. No names, generator identifiers,
  grading pairs or outside programs at inference. Keep only
  the requested word costs and the compiled expressions.
* Compare exact original programs, changing the binding
  of read variables to input slots, and including intermediate
  expressions. Try allowing one input to be another
  computation, starting with a single call or another
  archived subtree. Use imperative, type-checked execution
  in dependency order. Deduplicate by syntax. Charge actual
  evaluations, including intermediate and failed operations.
  Include compilation in learning costs. Validate every
  returned expression by expanding it to normal mark-28.
  Keep an exact replay control that does not even change
  the height or position of a read. Measure the effect
  outside the original complete-program successes.
* First ask whether the graph contains solutions missed
  by ordinary search at 10k and 50k on tune. For each
  variant collect a prefix of up to 32 fits and 10k
  operation proposals. Order by the student's prices,
  using frequency to break ties, and compare a frequency
  or fixed price order. Confirm the choices by standard
  grading. Estimate the best possible solve gain if we
  could recognize the correct proposals. This is diagnostic
  potential only. Predict at least two points of potential
  over standard search and a point beyond replay at 10k
  or 50k, with positive change at 4+. Check what share
  is also present among first matches and on unmet
  requests, before deciding whether a learned choice
  is worthwhile.
* If there is room, combine the graph with ordinary
  search, as an early prefix or a fallback. Debit all
  work from the same allowance. Require a point gained
  at a budget with positive change on longer work
  and at most half a point lost at the other, or at
  least 15% savings in both CPU and elapsed at equal
  accuracy. Compare a control with 25%, 50%, 100% more
  attempts as needed to cover both clocks and repeat
  close timings. Require a gain over unchanged bindings
  to credit transfer and positive paired intervals
  on excluded source groups before a dev comparison.
  No training on tune or evaluation. No locked test.

Evidence in `checkpoints/learning-value-20261221/` in
the main checkout.
