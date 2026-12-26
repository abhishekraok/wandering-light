# Can learning how a machine works set its own search prices?

## Before reconstructing operations, 2026-12-25 Pacific

[Exploration](traced-learning-without-requests.md) teaches useful
inverse programs using only the machine. Hand-set prices still have
a strong advantage in forward search. Try a simple source of goals
that will be available on a new machine. Hide one operation and
train the solver to replicate it using the others. Reward operations
whose removal would lengthen solutions to many different problems.
This uses the component reuse idea in [DreamCoder](https://arxiv.org/abs/2006.08381)
with problems constructed from the actions themselves.

* Use the small-value pool from the exploration study, equal prices,
  fixed reads, and distinct teaching and validation operands. Remove
  aliases matching the target on the teaching values. Synthesize
  expressions for each nonconstant operation with up to 50k attempts
  and 16 fits, replaying them on separate arguments. Require at least
  four different outputs in both pools. Keep one vote per distinct
  target behavior.
* Compare credit for being present in every shortest verified fit
  with fractional presence in such fits. This measures alternatives
  found, so a missing alternative may be an artifact of the search.
  Ignore reads in lengths and repeated calls in votes. Give actions
  mass one plus their evidence relative to the average, cap at
  eight and normalize. Compare with uniform prices, valid-call
  frequency, containment in other expanded definitions, inverse
  definition length, shuffling within signatures, and manual prices.
  Give every method the same operations and ordinary read cost.
* First predict a gain on new synthetic goals at 10k. Withhold
  related definitions from the votes using their input signature
  and quotation structure. Use a fresh exploration seed and omit
  argument tuples from the training trials. Report coverage and
  outcome on fresh arguments. Require a gain over uniform, valid-call
  frequency and shuffled credit here before proceeding to real
  tasks. Check sensitivity to operation order or other exploration
  seeds if a conclusion depends on a small gap.
* For a survivor use the same self-taught inverse rules for every
  price model, 10k and 50k on traced tune, then excluded groups.
  Require a point over uniform and within one point of manual
  at one budget, with 4+ also improving, or halve the remaining
  deployment cost gap with no accuracy loss. Credit a learning gain
  only for beating the cheaper controls at covered CPU and elapsed.
  Price all discovery and report amortization separately. No
  training on shown dev or tune tasks. No locked test.

Evidence in `checkpoints/learning-value-20261221/` in the main checkout.
