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

## A literal can become a useful second argument

![How much room there is to generalize an argument](../reports/learning-value-20261221/releasing-a-binding.png)

**6.17% of the correct solutions could be
shortened by using a more general function.**
For 1.86%, the required change in binding
had never appeared in practice for that
pattern. These cases include nested calls.
Start with all the unary patterns found
in practice. With only those already selected
for the library, the opportunity was 0.45%.

| New capability from all practice | Shorter | At 4+ | Actions saved |
|---|---:|---:|---:|
| Release repeated arguments | 1.48% | 1.60% | 0.46% |
| Vary a literal | 5.02% | 5.71% | 1.64% |
| Either | 6.17% | 6.62% | 2.03% |
| Exclude changes seen in practice | 1.86% | 2.28% | 0.62% |
| Ordinary additions by description savings | 21.93% | 23.97% | 7.32% |

* Correct 100k submissions on excluded
  training sources, expanded and recompressed
  with the ordinary library first. Added the
  same number of new functions to each of the
  broad and ordinary comparisons. Ordinary
  additions cover much more, but generalizing
  a binding gave a shorter answer than either
  control on 1.35%. Requiring every new use
  to be inside a larger program shortened
  1.29% relative to the original.
* Checked expression trees up to input
  permutations and commutative swaps. Require
  a difference in values on the shown inputs,
  in addition to the changed binding. The
  syntax-only opportunity was 6.24%. Excluding
  familiar changes drops a proposal if its
  changed binding occurred in any practice
  solution, even if its arguments happened
  to give identical values.
* The first matcher inherited the inducer's
  treatment of equal expressions as a single
  variable. It failed to recover 0.19% of the
  archived lengths. Permitting different
  variables to take the same expression restored
  every bound. Verified the original vocabulary,
  grade audits, exclusions, canonical matches
  and lengths. This study only recodes known
  solutions. It does not predict a solve gain.
* Registration `9faac66b`. See `d28kqb-results.json`,
  `d28kqc-checks.json`, `launch/d28kqbuild2.py`,
  `launch/d28kqscore2.py`, `launch/d28kqconfirm.py`,
  `d28kq.log`, `d28kqb.log` and `d28kqc.log`.
  2026-12-29 Pacific.

## Before using the extra argument to solve new problems

Can the learner price a variation it has never
seen? Try using the contexts where its parent
appeared. The original PCG library and verified
training solutions stay in use. New labels
come only from subtrees in the same solutions.

* Keep all new templates from the broad rule.
  For each unary pattern within a solution,
  nominate all of its extensions. Give
  equal weight to each distinct extension
  nominated by this solution. Give one vote
  per solution with nominations. Rescale the
  extra votes together to 10% of the original
  training action mass, and normalize to the
  old total before the fit. Use the same
  regularization. Also try 3%, restricting
  to releasing repeated arguments, literals,
  and proposals for which the relevant change
  in binding never appeared in practice.
* Compare with no additions, the same number
  selected by ordinary description savings
  with votes for actual matches, and permuting
  the extension labels within argument signature
  after fitting. Check the original fit,
  argument types, identity of the induced
  vocabulary, held-out source assignment
  and grade replay. Verify whether any new
  solves used an argument that was actually
  different in value. Distinguish those from
  effects on the ordering of other programs.
* Use the training exclusions with the same
  100k deployment as the recoding study. Count
  wrong answers and pair by source. The primary
  test uses all extensions at 10%. Seek 0.25
  points above no additions, a gain at 4+,
  and a lead over both comparison policies.
  An alternative needs 0.50 points and both
  leads to motivate another test. At least
  half the new successes should use the new
  freedom. Only then try timing the full
  learner against controls with more search.
  No dev or locked test. Seed 894231.
  Prefix `d28kr`. 2026-12-29 Pacific.

## The generalizations find wins and disturb other answers

![Solving with an extra argument](../reports/learning-value-20261221/generalizing-inputs-in-search.png)

**Keep the original learner.** Generalizing
an input added 0.10 points [−0.58, 0.78]
over the original library. At 4+ the change
was −0.14 [−1.56, 1.28]. Shuffling the
prices among new functions of the same
signature improved the result by 0.44
points [0.00, 0.88]. There is little support
for inheriting the parent's context.

| Credit for new functions | Solved | At 4+ | Wrong |
|---|---:|---:|---:|
| None added | 75.74% | 61.52% | 17.29% |
| All, 10% weight | 75.84% | 61.38% | 17.54% |
| All, 3% weight | 75.79% | 61.52% | 17.44% |
| Split tied arguments | 75.69% | 61.24% | 17.44% |
| Vary a constant | 75.79% | 60.96% | 17.19% |
| Only unseen changes | 75.40% | 61.10% | 17.73% |
| Ordinary additions | 76.23% | 61.80% | 16.85% |
| Shuffle the new prices | 76.28% | 61.94% | 16.85% |

* In the primary run, 1.07% of requests
  changed to a success and 0.97% lost one.
  Of wins, 63.64% called a new function,
  40.91% actually changed a binding in
  value, and 13.64% did so where that
  change had no example in practice.
  The shuffled control reached 40.91% and
  31.82% on the latter measures.
* Ordinary additions gained 0.49 points
  [−0.09, 1.07] over the original. Shuffling
  gained 0.54 [−0.05, 1.14]. Both gains
  remain uncertain. Single deployment CPU
  rose by 5.18% and 8.76%, respectively,
  by 8.49% in the primary. Same 100k limit,
  no training charge or further cost test.
* Reproduced the original fit and submissions,
  checked definitions and exclusions, replayed
  new calls on the visible examples in correct
  programs, and regraded. Intervals pair
  generating programs on reused training
  exclusions. Registration `cc61baa6`.
  See `d28kr-fit.json`, `d28kr-runs.json`,
  `d28kr-results.json`, `launch/d28krfit.py`,
  `launch/d28krgrid.py`, `launch/d28krscore.py`,
  `d28kr.log`, `d28krgrid.log` and
  `d28krscore.log`. 2026-12-29 Pacific.
