# Does agreement among computations predict useful work?

## Before counting equally cheap explanations, 2026-12-27 Pacific

The chart keeps the first computation producing each
distinct vector of results on the shown examples.
[Keeping the others](traced-alternative-fragments.md)
rarely made it possible to repair a proposed answer.
Consider a different question. **If several cheap
programs all give the same answer, is that value
more useful as an intermediate?**

[Semiring parsing](https://aclanthology.org/J99-4004/)
gives a way to count entire trees by summing over
choices and multiplying over children. Here we can
do this in one pass. Count each matching proposal
at the minimum price for that vector, and for each
one multiply the counts of the operand vectors.
An input read has one explanation. Keep separate
the simpler count of matching final applications.
A constant or accidental match could be very
common but useless. A popular calculation could
also be a good subgoal. A learner can test which
one happens on its own solutions.

* Use the frozen ungraded 25k practice model
  and learned backward steps at 10k and 100k
  on training tune. Make no change to search.
  Count only completed forward layers. Use
  the counts when those layers close, before
  any consumers run. Skip constants and reads
  as prediction subjects. Keep commutative
  symmetry breaking, the solver's typed values,
  pruning and charges. Do not count arbitrary
  rewrites outside this search. Check every
  original decision and grade independently.
* On each submitted tree label a forward
  intermediate useful if it occurs anywhere
  in the tree. Compare each useful computation
  to unused ones of the same price and kind
  on that task. For each positive, score the
  fraction outranked with half credit on ties,
  then average over eligible requests. Check
  selection bias from ties in **enumeration
  order** by reporting that baseline and
  matching by position. Show availability and
  results for late solves, unsuccessful fits
  and correct 4+ paths. Separate computations
  entering the chart only through a final
  backward step. Use no grades to drive search.
* Predict a useful effect from multiplicity.
  To pursue it require at least 55% paired
  preference after matching by position or
  at most 45% in the opposite direction on
  the correct 4+ paths at either budget. Check
  ties, the sign on submissions without grading,
  and whether it holds without expensive tree
  counts. If promising test changing the order
  online against a within-layer shuffle,
  reversed and plain, then charge learning and
  execution. Selection stays on tune, never
  fit there. No dev or locked test.

Evidence in `checkpoints/learning-value-20261221/`
in the main checkout. Prefix `kme`.
