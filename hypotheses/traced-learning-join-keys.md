# What can a solver learn to infer when it cannot undo an action?

## Before measuring the opportunity, 2026-12-25 Pacific

The [inverse learner](traced-learning-without-requests.md)
predicts an exact operand. Many operations lose information.
Try learning a key that narrows the search for an operand.
For an execution y = f(a,b), look for programs g and h such
that g(a) = h(y,b). Each result of h is a request for
**all** the available a with that key. Reject a proposal
unless f(a,b) really yields y on every example. Exact
inversion corresponds to an identity g. The same recipe
applies to a unary operation without b.

[Auto-Join](https://www.microsoft.com/en-us/research/publication/auto-join-joining-tables-leveraging-transformations/)
looks for transformations that enable equality joins.
[Forward and backward abstract interpretation](https://arxiv.org/abs/2304.10768)
can constrain a missing expression without identifying its
value. Here the representations are programs already in the
machine. Empirical agreement is fallible. A missed key can
lose a program. A constant key cannot save any work.

* First estimate potential from the earlier **mining** runs
  of the corrected teacher. Use the earliest verified solution
  in the existing harvest. Inline local definitions for the
  shared base operations. Inspect the last operation and
  each internal application, its arity and whether an exact
  inverse is available in either direction. Distinguish uses
  of diagonal rules with a repeated argument. Separately report
  the solutions found only after a training correction. This
  describes solved paths. It leaves the possible gain on
  unsolved tasks open.
* Discover pairs from task-free exploration as in the one-step
  learner. Start with a unary key g and a one-operation h, also
  allowing identity and projections. Use a second exploration
  seed to check transfer. Require both sides to vary, at least
  80% validation recovery, and a low collision rate on new
  arguments. Measure retained pair mass when crossing observed
  arguments with inferred requests, relative to testing all
  pairs. Exclude trivial restatements such as g = f for a
  unary operation. Test exact equality on separate draws too.
  Look at two-operation keys only when the first test finds
  useful variation and fails to cover common missing heads.
* Test coverage on the same training terms. How often can a
  missing last operation with no direct inverse be recovered
  on every shown input? Require evidence of at least 2% new
  overall coverage or 5% of the 4+ paths with a median 90%
  reduction in potential candidate pairs before investing in
  live indexing. Check that within-signature shuffling removes
  the gain. If promising, register a fixed-cost test against
  exact inversion, forward-only, shuffled keys and an unindexed
  retry. Charge key creation, indexing, verification and search.
  Never fit to tune or dev. Keep the locked test closed.

Private measurements in `checkpoints/learning-value-20261221/`
in the main checkout.

## Which steps lose information?

On the previously verified **mining** paths, 47.50% finish
with a word for which the self-generated menu includes a
compatible inverse direction. At 4+ this falls to 34.87%.
After a training counterexample the corresponding figure
is 37.25%. These are name and arity matches, with a diagonal
rule requiring identical bound subtrees. They can overstate
recovery on actual operands. Across all applications
including internal calls, 31.74% have a direction available.

A binary final application without a direction accounts for
24.32% of all verified paths, including 14.72% with a
nontrivial operand (a call with an input). At 4+ these are
20.04% and 16.76%. The most common missing **unary** heads at
4+ are sum (12.91%) and length (8.86%). Their outputs can
discard nearly all information about a required list. The
key experiment will exclude simply computing that same
function as its own key. A separate test will consider how
an agent can use these functions as goal predicates.

See `launch/keypaths.py`, `key-heads.json`,
`md-{first,second,third}.rows.jsonl` and `zdx.json`.
Use the earliest verified path. Expand each learned call
back to the operations known when it was learned. The
correction subset requires an actual earlier rejected fit.

## Comparing programs without recovering the missing input

![What remains after each transformation](../reports/learning-value-20261221/join-keys.png)

**The solver discovered useful comparisons from running its own
operations.** For example, to find a possible input to sort,
compare its sum with the sum of the goal. To find a possible input
to elementwise squaring, compare the dot product of the input
with itself against the sum of the goal. On fresh self-generated
arguments these relations held on 100.00% of eligible executions
and kept just 0.48% and 0.24% respectively of the crossed pairs.
A third finds the sequence at odd positions of a list by reading
the even positions of the list without its first element.
These are empirical observations under execution limits. Even
the obvious relationship between squaring and integer square
root held on only 96.15% of the fresh executions.

Discovery used the lifted vocabulary and no task data. It found
a key for 51.32% of eligible operand roles, including identity
keys. Require variation, at least 80% agreement in both discovery
and validation, and at most 50% of crossed pairs retained in
validation. Keep distinct behaviors. Rank first by validation
recovery then by the share of pairs retained, with cheaper
programs breaking ties. Use fresh values from seed 1 after
removing both earlier pools to check transfer. The measured
discovery step took 12.56 CPU seconds and 12.56 seconds elapsed
on separate logical cores during another run. Retime before a
compute claim.

### Coverage on previously solved training paths

All inlined paths replayed their original shown answers. The
table asks how often the final operation lacks a direction in
the earlier inverse menu **and** the discovered programs agree
on every shown pair from that path. The denominator is all
verified paths in that column. The stricter keys retain at most
10% of pairs in synthetic validation. The shuffled control
permutes entire menus among forward operations with the same
input signature.

| Final operation | Overall | 4+ | After correction |
|---|---:|---:|---:|
| Any qualifying key | 10.28% | 10.98% | 12.42% |
| Shuffled | 4.66% | 3.47% | 2.61% |
| Stricter key | **6.19%** | **9.06%** | **7.84%** |
| Stricter, shuffled | 0.11% | 0.19% | 0.65% |
| Stricter, perfect agreement on both original pools | 3.92% | 5.39% | 4.58% |

Among matches with any qualifying key the median synthetic
pair mass was 7.30% overall and 0.66% at 4+. Keeping only the
top-ranked key per operand role did not change strict coverage.
Across internal and final applications, stricter keys add
8.07% overall and 11.50% at 4+. These are opportunities in
previously solved programs. They say nothing yet about the
cost of computing the key or finding a missing input during
a new search.

The **binary** case is weaker. When the key is allowed to
use a known operand of a binary operation the additional
final coverage is 3.35% overall, 1.35% at 4+ and 0.00% at
the stricter cutoff in both. Length appears as a key for
several binary operations on lists. Its buckets are large.
Focus the first live trial on unary transformations.

See `launch/{keydiscovery.py,keyproof.py,learn-keys-ky.sh,plot-join-keys.py}`,
`ky.json`, `ky-proof.json`, `ky-discover.log` and
`ky-validate.log` in the same checkpoint directory.

## Before applying a learned key during a new search

Use the [last-operation test](traced-learning-goal-tests.md)
on a miss. Restrict the first comparison to unary operations
with a nonidentity key and at most 10% synthetic pair mass.
Try the larger menu with 50% mass separately. Use rank one
per role, with a compatible type for the goal. Prioritize
from the same trained last-operation predictions in all arms.

* A first-example lookup can use a single requested key
  h(y) per operation. Compute g(x) for each distinct candidate
  value x, sharing across repeated values. When the keys match,
  check f on the shown examples. A matching key alone is
  never an answer. Charge every computed column and cache
  miss. Compare with trying f directly on the identical
  menu, permuting keys within compatible argument and result
  types, and the original solver. Protect all previously
  submitted answers. Initial widths 4 and 16 with 10% or
  25% extra, handwritten joins, 10k and 50k tune.
* Compare grade, total CPU, elapsed, and cost of predicate
  evaluation on original misses. A cheap operation can cost
  less than its key. Predict a saving only when an expensive
  operation is replaced by a cheap test. Require 10% lower
  total solver CPU with equal or better accuracy or a point
  gain with positive 4+ and no more than half a point lost
  at the other budget. Charge discovery and fitting to the
  first deployment. Use the same rotated timings, spending
  ladder and excluded-group checks as for last-operation
  tests before any dev registration. Treat forward rules
  that merely lose fewer answers than shuffling as insufficient.
  Stop if a direct test works as well.

## Direct execution is cheaper on unary operations

**Stop at tune.** For every matched width, extra
allowance and key menu, a direct check of the proposed
last operation solves as much or more. The extra search
with keys executes 20.78% to 51.02% more operations and
takes 15.85% to 55.15% more CPU in that phase. A
selective relation learned from data can still be more
expensive to evaluate than the original operation.

| On a miss | 10k | 4+ | Search CPU | 50k | 4+ | Search CPU |
|---|---:|---:|---:|---:|---:|---:|
| Stop | 71.48% | 59.29% | — | 73.88% | 64.60% | — |
| Direct check | 72.16% | 61.06% | +10.2% | 74.57% | 66.37% | +13.1% |
| Learned key | 72.16% | 61.06% | +15.4% | 74.57% | 66.37% | +19.8% |
| Permuted key | 72.16% | 61.06% | +21.3% | 74.57% | 66.37% | +21.4% |

Table uses width 16, 25% extra attempts and the stricter
10% menu. Full job CPU and elapsed also rise with keys
over direct checks here, even before discovery and fitting.
Single timings. The disabled adapter reproduces the original
programs and attempts exactly. Independent grades agree.
See `launch/keytest.py`, `launch/keytest-src/`,
`key-tests-kt.log`, `kt10-proof.json`, `kt50-proof.json`
and `audit-kt{10,50}.json` in the same directory.
No dev or test. 2026-12-26 Pacific.

## Before learning to join using the effects of two changes

[Edits to one answer](traced-learning-local-changes.md#learning-from-the-axes-misses-both-targets)
predict parts of a table. **If an answer is given, can
the same idea find the operands?** Learn an outer
computation C from an earlier solution by replacing
two subtrees with arguments. Compute a row and a
column through anchor arguments u, v. For a target t,
look up b by matching

    change(C(a,v), t) = change(C(u,v), C(u,b))

and verify C(a,b) with a real execution. This costs
roughly the sum of the chart widths when the keys
are selective. Unlike an inverse for a single action,
a comparison could work across a sequence of actions
that individually discard information. The risk is
that the old direct inverses already cover most uses.

* Screen on the inlined verified mining solutions
  from `key-heads.json`. For each pair of distinct
  proper subexpressions abstract every occurrence
  leaving no other free inputs. Keep only two live
  operands with changing values. Require the same
  context on a different source program, considering
  either assignment to the holes. Measure matching
  on each path's shown operands crossed with one
  another. Look for keys that recover every diagonal
  match with the first pair as anchor, admit at most
  a quarter of crossed pairs, and see both axes vary.
  Require every crossed answer to agree with the
  proposed change for a stricter readout. Diagnose
  with and without the repeat requirement.
* Try integer difference and edits at either end of
  a tuple. Also try ratios of nonzero integers as a
  diagnostic. For the primary measure exclude paths
  with a compatible existing final inverse. Report
  separately contexts with a computed operand,
  multiple outer operations and 4+ paths. Predict
  that more than 2% overall or 4% of 4+ paths
  have new strict coverage from repeated contexts
  with a computed operand. Only then try searching
  with the rules and measuring costs against direct
  calls and a permutation control. Showing coverage
  in an already solved tree is optimistic about the
  availability of inputs in a real chart.

Private prefix `kza`. 2026-12-27 Pacific.

## Matching changes rediscovers what backward search already knows

**Stop at the coverage check.** Repeated two-input
computations permit accurate matching on 12.44% of
the solved training problems. Requiring the root to
lack a known inverse leaves 0.06%. That match was
the head of a zip of two lists. The two changes add
almost no reach to this solver.

| Requirement | All verified | 4+ | After a correction |
|---|---:|---:|---:|
| Two varying arguments in a repeated context | 42.61% | 52.41% | 47.06% |
| Also require a computed argument and strict matching | 12.44% | 14.07% | 7.19% |
| Also exclude known inverses | 0.06% | 0.00% | 0.00% |

Strict matching here means that comparing the
effect of the right argument against the first
column yields the same key on **every** row and
the diagonal query retains at most 25% of the
crossed pairs. The comparison allowing ratios,
the one dropping the repeat requirement, and
the one checking only the diagonal each leave
the last row unchanged. An outer function could
occur in another source without admitting the
same changes there. This is already generous
about how well the rule would transfer. Existing
inverse coverage is the earlier name and arity
test. It can overstate success at execution time.

See `launch/kza.py`, `kza.json` and `kza-b.log`
in the same directory. An initial run stopped at
the replay assertion. An undefined inner call on
a crossed pair had incorrectly invalidated the
other pairs. Propagating errors per pair restored
the original answers on every diagonal. No tune
or dev calls. 2026-12-27 Pacific.

## Before learning when a backward step should say nothing

An operation can be invertible on **part** of a
request. Knowing the smaller of two numbers and
one operand sometimes determines the other. When
it does not, an equality check on that example can
reject the very operand we want. Can the solver
learn to leave a hole there? This draws on [witness
functions in FlashMeta](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/01/oopsla2015-flashmeta.pdf)
and [forward and backward abstract interpretation](https://arxiv.org/abs/2304.10768).
Here all the rules come from probing a machine.
They can miss real solutions. A proposed match
still needs an exact forward check.

* On the [earlier self-generated inputs](traced-learning-without-requests.md),
  choose a single operation or the identity to
  propose the unknown argument of a binary action,
  given the known one and the target. Use both
  directions. If its proposal fails to produce the
  target, ask for no match on this example. On a
  success try to **refute uniqueness**. Learn a
  cheap change to the proposed argument that
  sometimes yields a different valid answer.
  When this happens do not constrain this example
  either. Use at most two unary operations as
  independent challenges. No human choice of
  challenge per operation.
* Select on the first exploration pool. Require
  at least 95% original-operand precision among
  predictions with at least 10% correctly recovered
  on both first and second pools. Check on a third
  disjoint exploration. Include the weaker rule
  using the proposal with a forward check but
  no challenge. Track disagreements where a
  different proposal was also valid. Leave the
  old inverse menu in place.
* On the earlier inlined verified mining paths
  require a missing direction at the root in
  the sense that no old direction was present.
  Require the actual unknown column to satisfy
  all active constraints with **at least two**
  examples constrained. If there are different
  directions, take the union of successes.
  Compare requiring every example constrained,
  removing the challenges, and permuting rules
  between operations of the same signature.
  Report coverage with a computed argument and
  specifically a computed **unknown**. Also
  report whether each observed operand can
  be singled out among cyclic shifts of itself.
* Pursue a real lookup test with at least two
  points of new coverage overall or four on
  4+ with a computed unknown, beating the
  shuffled rules. A gain over all examples
  constrained tests the value of missing
  information. Check the role of challenging
  uniqueness separately. Require 90% original
  operand precision on fresh explorations across
  predictions to proceed. No fitting on actual
  tasks, no access to dev or the locked test.

Private prefix `kna` in the same directory.
2026-12-27 Pacific.

## Challenging uniqueness identifies useful exceptions

**The extra coverage misses the bar for live search.**
The challenges led to new directions, especially
for minimum and maximum. When asked to undo a
maximum, the solver proposes the target. It
learned to try decrementing it. If that smaller
value also works, it leaves this example open.
On minimum it tried negation and squaring. They
can both miss an ambiguity, for instance at
zero. These are learned tests for a counterexample
to uniqueness, with no proof in the other direction.

| Method | Any new root | A computed argument | Computed unknown | Computed unknown, 4+ |
|---|---:|---:|---:|---:|
| Requiring every example constrained with learned challenges | — | — | 0.17% | 0.00% |
| Permute learned rules | 1.59% | 0.80% | 0.51% | 0.77% |
| Discover without challenges | 0.40% | 0.17% | 0.17% | 0.39% |
| Remove challenges after discovery | 2.39% | 1.65% | 0.57% | 0.58% |
| Learn and challenge | **5.34%** | **3.30%** | **1.65%** | **1.73%** |

Across all verified mining solutions, 1.59%
still matched a computed unknown and eliminated
every nonzero cyclic shift of that operand.
After an earlier error the coverage of a computed
unknown reached 5.88%, from 1.96% with challenges
removed. This population was selected by a
correction and is smaller. There is no evidence
that either operand would already be available
at a lower cost.

On fresh exploration inputs the chosen rules
with challenges recovered 78.76% and reached
99.97% precision among their predictions. Removing
the challenges but keeping the same proposals
gave 80.21% recovery and 88.84% precision.
Discovering without challenges kept a different,
easier set of directions, with 88.46% recovery
and 99.93% precision. These pooled percentages
include already known ways to invert an operation.
They check the original argument even when
another choice might also work.

Discovery used a square grid with side length
12 per signature and pool. It broke ties in
favor of fewer errors and shorter tests. For
pairs of challenges it tried each with the one
most efficient at eliminating wrong predictions.
See `launch/kna.py`, `launch/keydiscovery.py`,
`launch/kza.py`, `kna-rules.json` and
`kna-report.json`. 2026-12-27 Pacific.

### Before turning inverse predictions into votes

A wrong inverse guess on an example can still
leave several right guesses on the rest. A
candidate argument is a program, so a vote for
a particular result on one example supports
**every** program that gives this result there.
Look for a hypothesis supported independently on
several examples, in the spirit of [voting for
parameters in a Hough transform](https://www.sciencedirect.com/science/article/pii/0031320381900091).
Require actual forward verification for any
candidate used as an answer.

* Select the one-call or identity proposal with
  the most correct guesses of the missing operand
  on a synthetic exploration grid. Ties favor
  shorter expressions. Keep at least 10% recovery
  on both pools and varied correct values. Require
  a forward check on each guessed value to let
  it vote. Also try voting with the old challenged
  and unchallenged proposals. No need to infer
  uniqueness to vote. On fresh inputs check the
  new rule on the same cases with and without
  the check.
* On the same verified training paths, count a
  previously unavailable root as covered when
  the missing argument is computed and receives
  votes on at least a third of the examples, with
  at least two distinct correct values. Give
  it the strongest test available without a real
  search chart. Require strictly higher support
  than every cyclic shift of itself. Compare to
  requiring agreement with every active vote and
  to the earlier challenges. Shuffle the learned
  proposals across actions with compatible input
  types, and compare against just proposing the
  target. Track the contribution of different
  operators and vary the quorum to one half.
* Try retrieval on real charts at 2% overall or
  4% on 4+ for this strict readout, with at least
  a point over both target and shuffled at
  the qualifying threshold. Otherwise do not pay
  for an index. No task-driven fit. No dev or
  locked test. Prefix `knb`. 2026-12-27 Pacific.

## Allowing wrong votes reaches more of the old solutions

**Try retrieval.** On 6.19% of all verified mining
paths a computed unknown got support on at least a
third of the examples at a previously unavailable
binary root. At least two correct values were
distinct. Support beat every nonzero cyclic shift
of that column. On 4+ the same procedure passed
on 8.09% of paths. Shifts are a weak proxy for
the other values available in a search.

| Source of votes | Strict match | 4+ | At least half support | Require every active vote correct |
|---|---:|---:|---:|---:|
| Challenge uniqueness | 1.59% | 1.35% | 1.31% | 1.48% |
| Shuffled | 2.05% | 2.50% | 1.19% | 0.34% |
| Propose the target | 4.20% | 5.78% | 3.12% | 0.68% |
| Learn the most frequent correct guess | **6.19%** | **8.09%** | **5.40%** | 1.19% |

For integer division, given the divisor and
the result, the learner guessed their product.
The approach succeeds when the remainder is
zero on **some** examples even if the prediction
is wrong on others. Division accounted for
1.88 points of the 6.19%. Other common cases
were minimum, taking a prefix and rounding up
after division. On paths recovered after an
earlier error the learned rule tied the target
control at 11.11%.

On the fresh exploration the chosen rules
recovered the original input on 63.95% of trials.
Among predictions of the right type, requiring
the forward answer to match raised precision
from 64.95% to 68.39%. This is a study of
recall in solutions already known to be correct.
See `launch/knb.py`, `knb-rules.json` and
`knb-report.json`. 2026-12-27 Pacific.

### Before trying votes on real search results

* Start with the unchanged ungraded 25k policy,
  its discovered backward rules, lifted vocabulary
  and the new deferred index. Use 10k and 100k on
  training tune, with 10% for backward steps.
  Only examine requests with **no** submission
  after ordinary search. Check every original
  program, work charge and grade against the
  existing public implementation.
* For this opportunity test, expose all remaining
  deferred columns and index by example and result.
  Take the first 128 known operands per kind by
  cost and discovery order. Try learned directions
  for binary operations with no full binary inverse.
  Each query asks what program could be the missing
  operand. A vote must reproduce the target through
  a real forward call on that example. A program
  needs support on at least a third of all examples
  and two distinct results. Run the full program
  on all shown examples for any proposed answer.
  Rank by program cost, then rule and discovery
  order. Keep up to 64 successful paths and track
  saturation. Compare shuffled proposals with the
  same input types and just proposing the target.
  Record extra executions. The added work lies
  outside the original cap.
* Freeze before reading grades. Measure gain from
  the first new answer and possible gain with a
  perfect choice among stored answers. Include
  costs of errors and 4+ results. Do not count
  incomplete replays as failures. Require at least
  a point of possible improvement overall or two
  points on 4+, with more headroom than both
  controls, before implementing a paid version.
  No dev or locked test. Prefix `knc`.
  2026-12-27 Pacific.

## Votes on a known answer overstate what search can gain

**Stop here.** Even allowing the solver to pick a
correct answer whenever it had one, votes for a missing
argument recovered only 0.34% of all tune requests at
10k, and 0.00% at 100k. Selecting the cheapest answer
did just as well. Simply proposing the target tied
both. Shuffling the rules recovered 0.00% throughout.

| Original limit | Original solve | Extra solves, votes | Extra solves, 4+ | Extra wrong | Additional VM executions |
|---|---:|---:|---:|---:|---:|
| 10k | 67.70% | 0.34% | 0.88% | 1.72% | 398.73% |
| 100k | 72.16% | 0.00% | 0.00% | 0.34% | 320.49% |

The program bank left after failure is a different
population from the arguments of known solutions.
Exposing every deferred column was expensive even
as a diagnostic. Every alternative matched all shown
examples, so the extra errors are generalization
failures. No answer list saturated. The target control
used the same eligible argument slots as the learner,
a narrower comparison than on the stored proofs.

Froze each menu on visible examples before scoring.
Independently checked original programs, work and
grades against `kmf` on every request. See
`launch/kncnative.py`, `launch/kncbuild.py`,
`launch/knc.py`, `launch/knccheck.py`,
`knc-votes.json`, `knc-target.json`,
`knc-shuffle.json`, `knc-report.json` and
`voting-on-actual-searches.log`. No deployment
speed claim. Training only, 2026-12-27 Pacific.
