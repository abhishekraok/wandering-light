# Can a learner generalize beyond the arguments it saw?

## Before letting one variable become two

[Uncertain definitions](traced-learning-inside-new-functions.md#different-code-often-agrees-where-it-is-used)
sometimes gave a learner an extra argument.
It used the freedom. A caller can still tie
the two arguments together. Can the learner
find this opportunity deliberately when it
has access to all the verified programs?

One example is learning `dot(x, square(y))`
from an example where both inputs are the
same list. The original operation sums
cubes. With a second argument it can also
compute a weighted sum of squares. This
goes beyond [rebinding inputs](traced-program-rebinding.md)
while preserving repeated reads. Compare to
[choosing by argument variety](traced-choosing-composable-functions.md)
which uses observed variation.

### First test on familiar solutions to new problems

* Use verified 100k practice on the training
  exclusions. Recover the ordinary library.
  For a learned function of one argument with
  repeated uses, allow all splits of occurrences
  into two nonempty groups. Also try replacing
  a literal by a second argument. Keep connected
  functions with up to two arguments and the
  same size bound as ordinary induction. Remove
  duplicates up to commutative exchange and
  permutation. Set aside the ordinary vocabulary.
* Look for those templates in expanded correct
  solutions found with the original trained
  policy on excluded sources. Demand distinct
  bound expressions when claiming use of new
  freedom. Report whether the actual values
  differ on at least one visible example. Track
  occurrences inside larger programs and the
  part that still recurs after excluding all
  observed instances with changed bindings
  from consideration. This looks for analogies
  between solutions, with no new search.
* Repeat allowing all unary patterns from
  practice as seeds. Compare with equally
  many additions selected by ordinary
  description savings on the same solutions.
  Require a positive estimated compression
  saving per use when counting a new opportunity.
  Treat these as descriptive ceilings for
  known answers. Try a deployment if releasing
  an argument could shorten at least 1% of
  correct solutions, or 2% at 4+, beyond the
  original library, including off-diagonal
  calls. Expect literal changes to be more
  common than breaking ties.
* No dev or locked test. Evidence in the main
  checkout at `checkpoints/learning-value-20261221/`,
  prefix `d28kq`. 2026-12-29 Pacific.
