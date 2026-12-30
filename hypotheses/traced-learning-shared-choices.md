# Can final answers teach a shared function to every caller?

## Before passing constraints between programs

[Independent choices](traced-learning-coupled-choices.md)
share a prior. A codebase shares actual
functions. If several callers use an
unknown function, each rules out some
implementations for the others. See
[learning from callers](traced-learning-from-callers.md)
for a case with one missing function.
Here **every operation is unknown at once**.

* Reuse the fixed verified training programs,
  one seeded external example per program
  and the completed graphs from the
  [tree experiment](traced-learning-coupled-choices.md#most-of-the-prediction-gain-survives-hiding-every-intermediate-value).
  Introduce an opaque identifier at each
  call, consistent across uses of the same
  operation. The teacher randomly permutes
  the names. No student access to the key.
  This is extra supervision. No assumption
  that different identifiers have different
  implementations. Keep the input reads,
  types and wiring. Include constants.
* Train outside each generating group as
  before. Withhold every one-operation
  demonstration in the primary comparison.
  For each site collect the operations used
  in at least one accepted derivation. First
  keep just the sites that have a unique
  answer. Then intersect the sets across
  callers, then revisit each caller using
  the reduced menus until stable. Prune
  a value when no surviving derivation
  produces it or no surviving parent needs
  it. This adapts [constraint propagation](https://artint.info/3e/html/ArtInt3e.Ch4.S3.html).
  Repeated occurrences within a program
  share a menu. They need not agree in
  every retained path. Narrowing is sound
  but can leave impossible assignments.
* Freeze the dictionary before revealing
  the calls in excluded programs. Score
  the share of those calls with a unique
  implementation, and of complete programs
  that therefore require no further search.
  Require exact reconstruction of the
  original names, with zero false claims.
  Score all verified excluded programs
  including questions whose own inference
  did not finish. Check the original
  assignments survive. Show coverage of
  identifiers separately. This measures
  recovery from a known call graph, not
  solves from scratch.
* Repeat including simple programs and
  keeping only multi-operation questions
  where **no** site has a unique answer
  on its own. Attribute improvements to
  revisiting old calls only for a gain of
  two points over intersection alone in
  any setting. Predict at least 75% of
  calls and 50% of whole programs recovered
  on the primary comparison, plus a gain
  over using only unique sites. If most
  programs become executable directly,
  try learning online, charging for inference
  and updates. No dev or locked test.
  Seed 894191, prefix `d28ii` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
