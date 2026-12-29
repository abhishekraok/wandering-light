# Which new computations does a learner need to keep?

## Before reconstructing a new function from earlier ones

A solved problem can teach an executable
feature. As more arrive, keep a new one only
when a short description in the old features
fails. This would separate what the machine
has to remember from the number of things it
knows how to compute. A learned procedure could
play a role in explaining the next one even if
it never appears in that procedure's code.

[Fast Function Extraction](https://trent.st/content/2011-GPTP-FFX-paper.pdf)
selects a sparse model from constructed features.
[SymReg-MT](https://ancalime.de/download/publications/Zwick2014_LMCEatECML_SymRegMT.pdf)
shares features between related regressions.
Here both the incoming feature and the old ones
are executable programs invented by search.
Compare [exact matches](traced-same-function.md),
[library diversity](traced-diverse-inventions.md)
and [fitting one output](traced-finding-an-output-transformation.md).

* Replay the 96 functions from each of the
  one-pass PCG models learned on the training
  exclusions. Use their order of estimated
  compression savings. Treat each as a new
  black box on its own typed arguments. Start
  with the original lifted operations and raw
  inputs. Only keep an incoming function as
  a new feature if the current bank cannot
  reconstruct it. Do not use discarded
  functions to predict later ones. Record
  the reference and transformation needed
  to recover each discarded one.
* Use the [generated arguments](traced-teaching-by-example.md)
  and evidence floor from the earlier
  duplicate check. Require exact agreement
  including undefined results. Compare a
  direct alias, an affine transform of one
  function and a sparse affine expression
  using up to two. Require matching shapes
  for list operations, allowing a scalar to
  broadcast beside a list. Prefer aliases,
  then single expressions, then pairs with
  cheaper coefficients. Match proportional
  remainders as in the output study. Every
  retained recipe must also run on its own
  as ordinary mark-28, under the same limits
  as the teacher.
* Primary comparison uses the same argument
  signature. Also allow binding compatible
  arguments in any order, with repetition.
  Run the latter with the original primitives
  alone to see whether previously learned
  features add anything. Try simpler functions
  first and seeded random order on the same
  libraries. Freeze before evaluating on fresh
  generated arguments and a second challenge
  with wider integers and lists. A single
  difference anywhere invalidates a replacement.
  Report insufficient fresh evidence separately.
  Cross-check successful reconstructions with
  the independent interpreter.
* Expect at least 15% of incoming functions
  to be reconstructible with 98% precision,
  at least 5 points beyond aliases and 3 points
  beyond what the original operations already
  explain. Require those gains in confirmed
  replacements before trying a new deployment
  strategy. Include the cost of the recipes
  before claiming any memory or execution
  savings. No tuning, dev or locked test.
  Prefix `d28gp` in the main checkout's
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
