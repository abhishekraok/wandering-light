# How much does preserving the intermediate values cost?

## Before optimizing from whole-program observations

**Let the inside of a program change while
keeping the interface stable.** An intermediate
value may be expensive to compute exactly and
only partly observed by its consumer. A cheaper
program may also need changes on both sides
of a call. [Local rewrites](traced-learning-rewrites.md)
had limited transfer. Here give the optimizer
the actual program and a small specification
of what it has to do. Learn a replacement by
searching the implementations in the [packed
graph](traced-learning-coupled-choices.md#each-example-makes-the-next-cheaper-to-check).
This borrows the idea of [minimum-cost
extraction](https://cnandi.com/docs/popl21-cr.pdf#page=16).
Agreement on examples gives no equivalence
guarantee on other inputs.

* Use the same verified programs from
  fixed-price 100k training practice. Keep
  input reads, arities, types and wiring.
  Take the completed graphs for all visible
  examples from the staged search. Keep the
  old program on unfinished ones. No more
  search in this first diagnostic.
* Compare preserving every intermediate
  value versus preserving only the final
  result. Minimize summed fuel on visible
  examples. At a tie prefer fewer changes
  and then original menu order. Also minimize
  token length instead of fuel. Fixed wiring
  keeps the overhead of stack movement fixed.
  Count the entire emitted program. Verify
  with the ordinary interpreter. A discrepancy
  on the original, the graph or a replacement
  retains the original. Cross-check minima
  by brute force where there are at most
  256 derivations.
* Freeze the choices. Only then replay each
  full program on the withheld **training**
  examples. Report changed programs, wrong
  or refused outputs, visible fuel, unseen
  fuel saving with zero credit on a failure,
  and how often a cheaper choice needs a
  changed intermediate. Separate cases where
  changing just one operation suffices.
  Include the programs left unchanged in the
  total. This is an opportunity measurement,
  excluding compilation cost.
* Expect at least 5% less visible fuel for
  whole programs and at least two points
  more saved than preserving each intermediate.
  Test a way of checking replacements against
  the original on fresh inputs if this holds,
  or at least 3% of unseen fuel remains saved.
  Require 100% observed agreement before a
  timing claim. No dev or locked test. Prefix
  `d28ir` under `checkpoints/learning-value-20261221/`
  in the main checkout. 2026-12-29 Pacific.
