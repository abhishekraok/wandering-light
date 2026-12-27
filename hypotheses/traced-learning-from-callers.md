# Can the answer of a whole program teach an internal function?

## Before using calls in the programs that invented the function

A learner can [request examples](traced-choosing-demonstrations.md)
of a missing operation. Some evidence may already
be available. When several large programs call
the same function, a wrong implementation can
break any of them. Can feedback at the top select
a better implementation at the bottom?

Take the idea of a [program with a hole](https://people.csail.mit.edu/asolar/papers/Solar-Lezama09.pdf)
and let a search learner supply the programs,
the shared part to hide and the examples at the
top. Recover each part independently. The caller
may discard information, so agreement does not
guarantee local correctness. Only the operation's
signature and the anonymous call sites are visible
to the student. The teacher has access to the
original definition to set up the experiment.

* Start with inventions learned by ungraded search
  on training requests in the first order at 25k,
  `cpr0-25000`. Inline the evolving library in each
  submission. Find occurrences of each final
  invention **below** another operation. Use the
  original shown inputs and answers. Do not use
  grading examples or any dev data. Substitute
  the unknown call at matching occurrences in a
  caller and check the completed program with the
  original implementation. Report lost opportunities
  if that substitution fails. No examples of the
  invention at the root.
* Give the pupil all original operations at common
  prices. Provide the first two defined local
  demonstrations with different outputs from a
  supplied pool, where possible. Let search return
  up to 64 fitting programs in 25k proposals.
  Check the expanded programs directly on those
  examples. Compare the first valid candidate to
  the first one also satisfying every available
  caller. Fall back to the local answer on an
  empty intersection. Keep any unsolved lesson
  in the denominator. Report how often any
  alternative would have worked.
* Use the same training-only argument generator,
  fresh disjoint inputs and independent checks
  as in [the course](traced-teaching-by-example.md),
  seed 61. The primary score is the share of all
  inventions recovered on fresh inputs. Also
  measure recovery conditional on having usable
  callers and check changes in errors. This is an
  information test, with the same candidate bank
  for both policies. It assumes the larger programs
  and answers are already available. No claim
  about deployment or savings.
* I expect a gain of two points over local labels
  alone, five on the eligible inventions. If both
  hold try different orders. If the bank itself
  leaves too little room, study synthesis directly
  through callers before pursuing more ranking.

All paths below are under
`checkpoints/learning-value-20261221/` in the
main checkout. Prefix `cla`, 2026-12-27 Pacific.
