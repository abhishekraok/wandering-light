# Can a policy find its operations after losing their names?

## Before learning a decision tree of calls

A [portable learner](traced-recovering-operations.md#the-public-transfer-procedure-reproduces-the-saved-policy)
kept a useful policy after the underlying
machine changed. It knew exactly which
operations survived and their calling conventions.
**Can the old learner plan cheap experiments
that tell a new learner how to use a changed
machine?** Cost in experiments matters when
executing a call is expensive. Here the calls
are cheap. Measure both.

* Before the change, observe each ordinary
  operation on shared inputs for its signature.
  Include the original and challenge panels
  of the portable learner, closing each binary
  panel under swapping. Count an invalid result
  as one outcome. Consider both possible orders
  of arguments. Partition all candidate calls
  into classes that agree throughout a panel.
  Do not assume the class is correct elsewhere.
* Give the pupil only a list of opaque operations
  with input signatures and a way to query
  each on the panel. Use the same missing sets
  as `d28mb` in the first comparison. Randomize
  names, order and the order of the arguments
  to each binary call. Use the change seed
  for the permutations and an independent
  control order. No original indices, costs,
  implementations, action frequencies or real
  training requests in the identification rule.
  Do not force a one-to-one assignment or
  break ties by true identity.
* At each split choose the input that minimizes
  the sum of squared child sizes. Under a uniform
  choice this minimizes the expected number
  of remaining hypotheses after that query.
  [Generalized binary search](https://proceedings.neurips.cc/paper_files/paper/2010/file/1e6e0a04d20f50967c64dac2d639a577-Paper.pdf)
  motivates adaptive tests. Use input order for
  ties. Compare to taking the first informative
  query in a random order at each node and to
  using the same greedy order for a whole
  signature, splitting all unresolved classes
  at once. Stop once a class is identified.
  Compare to random order shared by signature
  and to checking every input. Use the same
  candidate set for all rules.
* Measure exact class recovery, identifiable
  operation and ordering, test costs and
  ambiguity separately, weighting calls
  equally. For ties, try the first hypothesis
  in old menu order with unflipped first.
  Check that choice against a disjoint panel
  of new arguments including failures. Also
  report exact old-name recovery weighted by
  use in archived practice. Predict at least
  98% agreement on behavior and at least 25%
  fewer new calls than the informative random
  order. To credit adaptivity require 10%
  fewer calls than the shared greedy order.
  Require full class agreement with exhaustive
  tests. Report both clocks separately, without
  a speed claim from call counts.
* If identification works, check that prices
  and programs transfer under this weaker
  interface. Then test new meanings outside
  the learner's possible explanations. This
  screen assumes all survivors really came
  from the old machine. No dev or locked test.
  Prefix `d28mi`. 2026-12-30 Pacific.
