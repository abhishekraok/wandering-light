# Can programs learned by search replace each other's calls?

## Before planning the whole set of answers

[Predicting one more answer](traced-learning-to-read-answers.md)
assumed some procedures were already running.
Now suppose a caller wants **all** of the results
on each request. Which procedures should the
system actually run? This is a version of
[multiple-query optimization](https://drum.lib.umd.edu/items/dc467374-f73b-42c6-8298-8a4a745191e1).
Here we see only the old calls and answers.
We have to learn the relationships before
using them. A false one can break every later
calculation that depends on it.

* Use the earlier sequence and integer procedures
  in `wxs-frozen` and the separate inventory in
  `d28er-inventory`. Run each collection and
  machine separately. No names or code used
  to predict answers. Preserve the output type
  of each routine. Compare values as integers
  or sequences of typed items, including nested
  items. A text input is available as characters
  and as character codes.
* Ask about the same nonempty inputs for all
  routines. Try to obtain each answer directly
  from the input or from a single other answer
  by identity, negation, absolute value, adding
  or subtracting one, doubling, squaring, taking
  length, reversing, sorting, keeping first
  occurrences, dropping the first or last,
  taking the first or last, minimum, maximum or
  sum. Use numerical operations only on integers,
  and numerical reductions only on integer lists.
  Admit an edge only when it reproduces every
  training answer exactly and the target varies.
  Include answers reachable from the input
  by up to **two** operations for free, even
  when the intermediate procedure is absent.
  No missing result in a learned relation.
* **Fewest original calls in this model.**
  Close the free set under the directed edges.
  In the remaining graph contract strongly
  connected components. Each source component
  requires a direct call to a member. One
  such call suffices since it reaches every
  member. The resulting acyclic graph is
  reachable from its sources. Use the first
  member in fixed inventory order. Extend
  breadth first from free results and those
  original calls. Check the optimum against
  exhaustive enumeration on small graphs.
  This minimizes the number of direct calls
  for fixed available edges. It does not
  minimize time or guarantee validity.
* Contrast input expressions alone, sharing
  equal outputs alone beyond that, a single
  ordered pass using earlier results, and
  the graph plan. Charge a direct call if
  the proposed calculation lacks an answer.
  Report the share of all procedures completely
  reproduced without direct calls, the share
  actually needing another procedure, calls
  saved after fallback, and agreement for
  whole procedures and individual proposals.
  Count a refusal as a failure of a replacement.
  Include all procedures in the population.
* Fit on the short prefixes of ordinary
  streams over the small alphabet, then
  separately include repeated, alternating,
  and ordinary inputs over the full alphabet.
  Use up to length 8 in the first fit and 16
  in the second. Freeze before independently
  testing common and fresh inputs up to
  length 32, including patterned streams.
  Fresh inputs include numerical values up
  to magnitude 250 and control characters in
  addition to printable ASCII. Use seed
  785209. Verify using teacher outputs and
  track whether a failed replacement reflects
  an error one step away or inherited one.
* Expect at least 5 points of additional
  completely recovered procedures beyond
  input expressions and equality on stack
  and on a Python group, especially with
  short answers. Require that gain on the
  later inventory with at least 99% of
  proposed procedures fully correct and
  99.9% agreement per predicted output
  before timing. To credit planning over
  ordered reuse require a further two
  points and no loss of accuracy. No
  dev, test or synthesis score claim.
  Evidence in `checkpoints/learning-value-20261221/`,
  prefix `d28pt`. 2026-12-30 Pacific.
