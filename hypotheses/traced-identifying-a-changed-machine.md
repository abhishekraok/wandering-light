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

## A few adaptive tests recognize familiar behavior

![Test calls and costs after changing names and arguments](../reports/learning-value-20261221/recognizing-operations-after-an-interface-change.png)

**Use an adaptive test tree when new calls are
expensive and the old menu is known.** It used
1.95% of the calls required for the exhaustive
panel. It saved 29.65% against a random informative
test at each step and 12.62% against a shared
greedy order. The savings over the latter ranged
from 11.35% to 13.86% across machine changes.
All methods agreed on 100% of the panel classes.

| Rule | New calls vs exhaustive | Planning CPU | Planning elapsed | Identification CPU | Identification elapsed |
|---|---:|---:|---:|---:|---:|
| Exhaustive batches | 100.00% | 17.99 ms | 18.92 ms | 167.31 ms | 175.95 ms |
| Shared random order | 5.97% | 4.17 ms | 4.39 ms | 24.40 ms | 25.66 ms |
| Shared greedy order | 2.23% | 108.68 ms | 114.33 ms | 9.60 ms | 10.10 ms |
| Random informative test | 2.83% | 3.89 ms | 4.09 ms | 11.89 ms | 12.51 ms |
| Adaptive greedy test | **1.95%** | 36.29 ms | 38.16 ms | 8.57 ms | 9.02 ms |

* The common old menu observations cost 292.22 ms
  CPU and 307.31 ms elapsed. Timing is a screen,
  with medians across changes. Planning can be
  shared. With cheap calls and a single change,
  the random informative rule is cheaper overall.
  Weighting each operation equally instead of
  summing its panel calls gives 11.04% of the
  panel on average for the adaptive method.
* 96.14% had a unique old name and 91.74% had a
  unique name and order. The first consistent
  candidate recovered the original name 98.15%
  of the time and both name and order 96.22%.
  Weighted by use in successful archived practice
  the name match was 100%. Name collisions include
  less-than with reversed greater-than. Commutative
  calls conceal their argument order.
* **100% of nonconstant calls** agreed on the
  entire fresh panel, including failures. This
  result concerns old operations in an unknown
  order with their input types supplied. A new
  meaning or a difference outside both panels
  could defeat identification. Reusing a policy
  also requires binding executable code and
  handling missing operations.
* Registration `2b410bea`. See
  `checkpoints/learning-value-20261221/` for
  `d28mi-results.json`, `d28mi.log`,
  `launch/d28miidentify.py`, `launch/d28migrid.py`
  and `launch/d28lqcheck.py`. No dev or locked
  test. 2026-12-30 Pacific.

## Before moving a working solver across an unknown naming convention

**Do behavioral matches carry the learned search
order and its solutions?** Retain the previous
[portable policy](traced-recovering-operations.md#the-public-transfer-procedure-reproduces-the-saved-policy),
old operation descriptors and the adaptive test
tree. Keep the same changes as above. Give the
pupil only the surviving opaque handles, types
and query outcomes. Let the executor compile a
handle call, including the cost of any argument
swap in the resulting VM program. The pupil
cannot inspect its body to decide what it does.

* For each handle, assign the first matching
  candidate and keep the first handle when
  assignments collide. Restore calls in old menu
  order. As a secondary comparison bind every
  equivalent old name to its first matching
  handle. Prefer the unflipped explanation on
  ties for a name. Use original symmetry
  declarations after matching and the same
  uniform initial prices. Compare to being told
  the true name and order for each handle on
  the same new machine. Use the same adapters.
* Rebuild missing operations from stored
  examples with up to 100k attempts as in
  `portable.restore`. Check each body comes
  from the handles and the indicated wiring.
  Use the old parameters with all surviving
  and rebuilt calls and all available inventions.
  No new practice or backward search. Run at
  100k on the same excluded training sources
  as the portable policy, grading every result.
  Report common prices, programs, correct,
  wrong, 4+ and deployment costs. Measure
  how often *action sequences* agree, since
  expansions can differ. Pair by machine
  change and generating source.
* Predict at least 95% action agreement among
  requests answered with known names, a loss
  below one point in solves and no more than
  one point extra wrong. Require the lower
  paired 95% bound above minus one point to
  claim solve retention. Report the same
  contrasts for all matches. Use a single
  timing screen with no efficiency claim.
  Keep dev and the locked test closed.
  Prefix `d28mk`. 2026-12-30 Pacific.

## Before letting the machine offer new operations

**Can inexpensive challenges prevent a learner
from attaching a familiar meaning to a new
function?** The tree identifies a candidate
once all other known candidates have been
eliminated. It has no reason to check a
prediction made by every surviving candidate.
The [signature experiment](traced-discovering-signatures.md#old-operations-teach-a-short-test-for-new-ones)
suggests we can learn good tests for functions
the planner has never seen.

* Plan from the same old calls as above. Generate
  plausible alternatives by applying **one old
  unary operation** to an input or the output of
  an old call of positive arity. Respect inferred
  input kinds and use the original query interface.
  Retain distinct response vectors that would
  fool the old tree and then disagree somewhere
  on its panel. Learn which extra query at a
  leaf would expose the most remaining impostors.
  Stop on a mismatch. Break ties by panel order.
  Fall back to an unused input with the most
  distinct responses across the old candidates.
* Compare no challenges, one and two more calls,
  uniform random unused tests (32 orders),
  picking the most diverse response column
  alone, and exhaustive testing. For a simple
  control prioritize valid calls on small
  nonempty arguments. Test every familiar
  nonconstant operation, and every invention
  in the portable models, with both argument
  orders on binary functions. All offers have
  opaque handles. The planner cannot inspect
  the invention, its source or its occurrence
  in practice. Fix every rule before opening
  the new results.
* Deduplicate by signature and behavior across
  the original and fresh panels. New means
  **no** old match on the combined panel.
  Measure acceptance of new behavior in error,
  rejection of known behavior, the share of
  exhaustive queries including recognition
  and a check of the disjoint fresh panel
  (seed 791837). Report errors still possible
  with exhaustive tests. Score paired rules
  on the same offers. Report planning work
  separately from new calls. No runtime gain
  follows from the number of queries alone.
* Predict at least a 50% reduction in wrong
  acceptances with two learned challenges
  compared with no extra calls, no known
  rejections, and at most 10% of exhaustive
  calls across all offers. Prefer the learned
  rule only for a further 20% reduction over
  the best simple control at that allowance.
  If cheap checks work, test a change outside
  this vocabulary. No dev or locked test.
  Prefix `d28mo`. 2026-12-30 Pacific.
