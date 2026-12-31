# How can search use partial knowledge of a function?

## Before dividing a forecast among plausible implementations

With just a few tests the learner can
[recover many programs](learning-what-to-ask-once.md#confirming-guessed-functions-improves-search-on-the-stack).
Usually we pool the predicted use of
unidentified names and share it equally
among unused primitives. But a test that
fails to identify a function can still
rule out many choices. And a forecast of
a call to an unavailable template may
help with its components.

* Freeze the mandatory confirmation policy
  and its 2k applications per request. Reuse
  its exact stream of tests, votes and costs.
  Fit no new weights. Keep all original
  operations, features, libraries, rounding
  and 10k and 100k search limits. Use each
  request as it arrives. Keep later requests,
  name keys and grades hidden until answers
  are fixed.
* Reproduce the ordinary confirmed policy.
  Compare to binding every unique lead,
  including tentative ones. Keep the same
  set of executable templates for all rules
  that use tentative answers. If a name is
  unresolved, spread its predicted use
  uniformly among implementations with its
  input signature. For a name with tied
  positive support try spreading its use
  over just those tied leaders. In both
  cases send the mass with no observed
  signature to the ordinary unused pool.
  Allow aliases.
* Primary rule uses the leaders and, if
  a blocked template is predicted, divides
  its mass equally between the distinct
  names it mentions before spreading their
  mass. Compare to omitting that step, to
  using signatures alone without it and to
  doing it with signatures alone. Charge
  every executed operation in search.
* Expect a 0.5-point gain over confirmed
  search at 100k and a positive stream-paired
  95% lower bound over both ordinary controls,
  no loss on 4+, no more than 0.5 points
  more wrong and no growth in executions.
  Compare at 10k and in early and late
  requests. Also include full identification,
  verified practice and fixed search. Prefer
  the simpler rule if it passes too. Credit
  an ingredient only with a positive paired
  lower bound over its removal. Check price
  calculations, charges and every submission
  independently. No timing, dev or test.
  Prefix `d28vg`, 2026-12-30 Pacific.
