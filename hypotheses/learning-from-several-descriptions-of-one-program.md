# Should the learner commit to one way of writing a solution?

A search finds a program. Some parts can
become calls to functions invented during
practice. Two overlapping functions can
explain the same work, and one function
can call an input twice. The [current
library](../experiments/traced_fragments/library.py)
keeps one shortest description. This may
teach arbitrary decisions as facts.

## Before distributing credit over equivalent descriptions

Adapt the idea of [summing derivations in
a tree grammar](https://aclanthology.org/P06-1109.pdf#page=4)
to learning a search policy. Hold the expanded
expression and the learned vocabulary fixed.
Ask if knowing the expression but not how it
was split into functions is better supervision.

* Reproduce the usual combined solver's 100k
  verified lessons, libraries and fitted prices.
  Use the library's instantiations and canonical
  order for commutative arguments. At each node
  consider the original operation and every
  matching learned pattern. A repeated hole
  contributes its argument just once. Exclude
  algebraic rewrites. Verify that the shortest
  derivations give the old lengths.
* Assign a fixed probability to reading an input,
  using the pooled fraction of reads in original
  shortest descriptions. Divide it over the
  available arguments. Spend the remaining mass
  according to the initial PCG policy. Multiply
  these factors down a derivation, sum over
  derivations, and normalize within each solution.
  This is a weight on trees. No correction for
  type failures, termination or missing programs.
  Check total weight and expected counts by
  independent enumeration on small cases.
* Fit prices once with expected operation counts,
  using the same smoothing and regularization.
  Keep the same stopping model. Compare taking
  only the most probable derivation, weighting
  every shortest derivation equally, and using
  the marginal operation prior for the weights.
  Include the current learner. Check how much
  credit moves, especially among equally short
  descriptions. Evaluate code lengths by summing
  derivations on independently solved programs
  from excluded training sources, keeping the
  same read probability. Report the change
  in rounded prices as well.
* Separately compare on training tune at 10k
  and 175k, using compiled loops, early
  predictions, indexed search and affine fitting.
  Regrade independently. Expect a reduction in
  code length and a gain on long problems from
  expected counts. Advance a rule to searches
  on excluded sources for a 0.50 point mean
  gain, positive at 175k and positive mean
  on 4+, or 1% shorter code without more than
  0.25 points lost at either limit. To attribute
  a win to summing the alternatives require
  a gain over choosing the likeliest one. Prefer
  a simpler control within 0.10 points. Charge
  for fitting before any dev comparison. No
  test. Prefix `d28up`, 2026-12-30 Pacific.
