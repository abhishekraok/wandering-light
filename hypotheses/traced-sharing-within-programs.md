# Does reusing a computed value help search find a new expression?

## Before pricing repeated subexpressions, 2026-12-25 Pacific

The solver stores the result of a calculation once. Its price
still counts every appearance of that calculation in a tree.
For example, if it has `b = g(a)`, a new `f(a,b)` includes
the price of `a` twice. [Learned functions](traced-open-search.md)
can already absorb repeated terms in common patterns. Try cheap
references to values discovered on **this** request, even if the
combination never appeared in the archive.

* Test immediate child references in either argument position
  and identical arguments, separately and together. Charge
  an input read (3) for repeated use if cheaper. Also try a
  partial discount to half price rounded up, floor 3. Enumerate
  eligible calls directly. Avoid later full-price duplicates.
  Preserve the ordinary expanded answer, fuel and grading.
  Only change the order of forward search. Keep the ordinary
  joins, with forward fragment costs as stored.
* Compare to no discount and to a discount for another operand
  of the same type and price outside the parent tree when
  available. Measure how often the new proposals fire, change
  the first answer, solve a miss or introduce a wrong answer.
  Check the disabled solver against existing attempts and answers.
  Look for relevant sharing on archived training paths before
  and after calls are compressed, separately from useful sharing
  discovered at search time. Learning which references to use
  is a later question if the opportunity is large.
* Start with the corrected student, 10k and 50k attempts on
  tune, delayed execution, caching, lifted words and 10% joins.
  Require a point over the original and matched control on at
  least one budget with positive change on 4+ and no more than
  half a point lost at the other, or 15% lower total CPU and
  elapsed with no loss. Give the faster control 25%, 50% or
  100% more attempts as required for both clocks. Rotate
  promising comparisons and require positive paired 95%
  intervals by source on held-out training groups before dev.
  No fitting on tune, dev or locked test.

See `checkpoints/learning-value-20261221/` in the main checkout.
