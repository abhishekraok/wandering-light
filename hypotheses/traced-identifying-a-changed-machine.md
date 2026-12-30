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

## Learned challenges expose unfamiliar operations on this panel

![Challenging the first identification on stack programs](../reports/learning-value-20261221/testing-unfamiliar-operations.png)

**The first identification accepted 27.40% of
new behaviors as familiar. One extra learned
test cut that to 1.37%, two to 0.00%.** All
methods recognized 100% of familiar behaviors.
The full panel also separated the groups. The
best simple rule was close. Both comparisons
apply to the particular programs tested.

| Choice after identification | False acceptance with one extra | With two extra | Calls with one | With two |
|---|---:|---:|---:|---:|
| Stop immediately | 27.40% | 27.40% | 1.55% | 1.55% |
| Small inputs | 17.81% | 9.59% | 2.40% | 3.23% |
| Random order | 9.46% | 5.52% | 2.40% | 3.21% |
| Most distinct results | 6.85% | 1.37% | 2.40% | 3.20% |
| Simulate changes and expose them | 1.37% | 0.00% | 2.40% | 3.19% |
| Full panel | 0.00% | 0.00% | 100.00% | 100.00% |

* Calls are relative to exhaustive queries
  over all offers. With two learned challenges,
  familiar operations took 3.30% of exhaustive
  calls and unfamiliar operations 2.46%.
  Each wrong match by the original tree also
  disagreed on the disjoint fresh inputs.
  Across distinct signatures and response
  vectors, 23.17% of offers were new.
* **Planning is expensive.** The original
  table took 0.35 s CPU and 0.37 s elapsed.
  Generating alternatives and choosing queries
  took 42.34 s CPU and 44.54 s elapsed, using
  about 124 times as many additional old calls
  as the original table. The calls saved on
  a single cheap new machine cannot pay that.
  Pick diverse responses there.
* The planner never saw which inventions were
  being offered. Composing old calls might
  still produce the exact same behavior as a
  later invention. This test gives no guarantee
  on a change outside those compositions or
  inputs. Replayed the requests against complete
  tables and checked every surviving hypothesis.
  Registration `8217cab0`. See
  `checkpoints/learning-value-20261221/` for
  `d28mo-results.json`, `d28mo.log`,
  `launch/d28mogrid.py`, `launch/d28mochoose.py`,
  `launch/d28miidentify.py` and
  `launch/d28lqcheck.py`. No dev or locked test.
  2026-12-30 Pacific.

## Before learning challenges entirely from old observations

**Can we plan the tests after losing the old
machine?** A learner with a record of the
answers it got knows what some compositions
will do. For instance, if a function returns
an input from the recorded panel, it knows
the response of every compatible function
to that input. Elsewhere it can leave a blank.

* With the same tree and panels, compose the
  old response tables one step at a time
  as above. Use a partial composition only
  at a leaf reached by recorded responses.
  Count a challenge as exposing the alternative
  only if its response is known and different.
  Follow the same greedy choice, tie rule
  and diverse fallback. No extra old calls.
  Check coverage against the original learner,
  measuring whether it had generated the
  entire panel vector of each new operation
  that passed identification. Repeat the old
  planning separately to measure this.
* Use one and two challenges. Compare the same
  controls as above. Check selections against
  full observations. Report both clocks for
  planning in isolation. Prefer the table if
  it gets within two points of full simulation
  on false acceptance with two challenges,
  saves 80% of planning CPU and retains every
  known match. The stack cases were already
  examined.
* Test transfer of the rule on [typed Python
  functions](traced-discovering-signatures.md#python-exposes-more-working-inputs-than-declarations).
  Use the declared input signature. Try the
  original functions and contiguous compositions
  of at least two calls from solved requests on
  both discovery streams at 1024. Use distinct
  sequences, then distinct observed behaviors
  as above. Include input types offered by the
  old menu. Combine the original sample inputs
  with alternate entries of the independent
  Python panel starting at the first position.
  Keep the rest for grading. Booleans have no
  additional values. Preserve observed output
  types and handle invalid calls explicitly.
  Cap intermediate allocation and skip unsafe
  trials before computing rates.
* Expect at least a 50% reduction in wrong
  acceptance on Python too, at less than
  exhaustive calls, with no lost familiar
  behavior. Credit learned challenges only
  for 20% fewer errors than the best simple
  rule with the same allowance. Report the
  floor from the full query panel. Keep
  recognition and correct binding separate
  if old functions coincide on that panel.
  No dev or locked test. Prefix `d28mq`
  for stack, `d28mr` for Python.
  2026-12-30 Pacific.

## Old response tables teach challenges on a different machine

![Simulating contrasts from old responses on both machines](../reports/learning-value-20261221/testing-on-a-new-machine-from-saved-responses.png)

**Compose saved observations on typed Python.
Ask for the most diverse results on stack.**
On Python, challenges learned without executing
the old machine reduced false acceptance of
unfamiliar functions from 14.90% to 1.54%.
The strongest simple control reached 2.02%,
a relative error reduction of 23.61% from
learning. On stack, diverse responses beat
the table learner by 1.37 points.

| Rule after recognition | Stack false acceptance | Stack calls | Python false acceptance | Python calls |
|---|---:|---:|---:|---:|
| None | 27.40% | 1.55% | 14.90% | 13.23% |
| Small inputs | 9.59% | 3.23% | 3.11% | 16.61% |
| Random | 5.52% | 3.21% | 3.09% | 16.51% |
| Diverse outcomes | 1.37% | 3.20% | 2.02% | 16.43% |
| Compose observations | 2.74% | 3.20% | 1.54% | 16.23% |
| Entire panel | 0.00% | 100.00% | 0.45% | 100.00% |

* All methods correctly bound 100% of the
  familiar behaviors on these panels. Calls
  include recognition, with early stopping
  at a disagreement. The short rules allow
  up to two more tests. With just one,
  composition scored 5.48% and 3.65% false
  acceptance against 6.85% and 5.27% for
  diverse results on stack and Python.
* **The old simulator had generated the
  exact response vector** of 41.10% of new
  stack behaviors and 45.00% of the ones
  initially mistaken for familiar. Outside
  that overlap, 25.58% passed the initial
  recognition. Both the full simulator and
  the table learner brought this to 0.00%.
  The table makes no further old calls but
  can only compose examples it has seen.
  Its overall error missed the two point
  target against full simulation.
* Stack planning took 3.14 s CPU and 3.32 s
  elapsed, saving 92.58% and 92.56% against
  the original simulation. Repeating that
  simulation while recording overlap took
  45.35 s CPU and 47.74 s elapsed. Python
  planning took 66.66 ms CPU and 70.16 ms
  elapsed. These are single planning runs,
  including controls. There is no claim of a
  speedup on a full job.
* Used distinct behaviors of contiguous
  parts of verified Python search programs.
  The second machine's mixture had 96.85%
  new behaviors
  versus 23.17% on stack. Report rates
  within each group. Fresh inputs exposed
  changes invisible even to exhaustive
  queries on the initial Python panel.
  Restricting to cases with fresh operands
  gave 1.65% versus 2.16% false acceptance
  for learned and diverse tests. No allocation
  cutoff fired. No tuning on these comparisons,
  dev or locked test.

Registration `c2a0cebb`. See
`checkpoints/learning-value-20261221/` for
`d28mq-results.json`, `d28mr-results.json`,
`d28mq.log`, `d28mr.log`, `launch/d28mqgrid.py`,
`launch/d28mrgrid.py`, `launch/d28mqchoose.py`,
`launch/d28mogrid.py`, `launch/d28mochoose.py`
and `launch/d28lafix.py`. 2026-12-30 Pacific.

## Before publishing the same query planner for both machines

* Expose one planner that accepts only typed
  inputs and a table of old responses. Let it
  ask the new operation for a response at a
  time and return the remaining old candidates,
  including ties, or decline the identification.
  Include diverse and compositional challenges.
  Keep the behavior of unchallenged recognition.
* Reconstruct both panels and the exact unknown
  operations, then check every recognition path
  in the results above, the extra queries in
  order and the resulting choices through two
  challenges. Test missing evidence, known
  failures, ties and exhausted question sets
  separately. Require exact parity for both
  machines. Keep this optional. No new tuning,
  timing, dev or locked test.
  Prefix `d28ms`. 2026-12-30 Pacific.

## The shared planner reproduces both machines

**100% agreement on both the stack and Python
interfaces.** The [public planner](../experiments/diagnostic_queries.py)
in `f9b0d271` reproduced every query, stopping
decision and surviving candidate set in the
[previous comparison](#old-response-tables-teach-challenges-on-a-different-machine).
This includes recognition alone and one or
two challenges, for both the diverse rule
and composition. The [example](../docs/GUIDE.md#recognize-a-call-without-its-name)
runs without any saved artifacts.

* The first lint check caught a loop capture
  and a test parameter style error. Corrected
  both. Lint, the guide example and the
  [focused tests](../tests/test_diagnostic_queries.py)
  all pass.
* First replay matched stack and stopped at
  the Python response table. The set returned
  for dictionary keys printed in a different
  order. The seed setting in the original
  launch applied to warmup only. Python hash
  seed 1 reproduced the archived representation
  and matched the original decisions exactly.
  With seed 0, checked set equality on changed
  responses and aligned by the underlying
  sequence of functions. The representation
  digest changed for 0.05% of behaviors and
  all questions, sequences, decisions and
  scores were identical.

No new search grades or timing conclusions.
Registration `8d30e344`. See
`checkpoints/learning-value-20261221/` for
`d28ms.log`, `d28msinspect.log`,
`d28msmatch.log`, `d28msorder.log`,
`d28ms-results.json`, `d28ms-alternate.json`,
`launch/d28msgrid.py`, `launch/d28msinspect.py`,
`launch/d28msmatch.py` and `launch/d28msorder.py`.
2026-12-30 Pacific.

## A learned policy survives the loss of operation names

![Solver behavior after renaming surviving operations and changing argument order](../reports/learning-value-20261221/taking-a-policy-across-renamed-operations.png)

**The action sequence matched on 99.96% of
requests answered with known names.** Solves
were within the registered one point margin.
The first consistent match sufficed. Using
every compatible name also worked.

| Interface | Solved | Solved on 4+ | Wrong | Same actions | Same expanded code |
|---|---:|---:|---:|---:|---:|
| Told surviving names and order | 65.42% | 46.37% | 15.17% | 100.00% | 100.00% |
| First match | 65.43% | 46.38% | 15.17% | 99.96% | 91.15% |
| All matches | 65.42% | 46.35% | 15.17% | 99.98% | 91.17% |

* Compared to knowing the changes, solves
  changed by +0.01 points [0.00, +0.05] with
  the first match and −0.01 [−0.04, 0.00]
  with all matches. Wrong changed by 0.00
  [−0.03, +0.04] and 0.00 [0.00, 0.00].
  Intervals pair 95% over generating sources
  and changes of machine. Differences use
  unrounded rates.
* With the first match, 98.61% of the known
  menu was present and 99.87% of the prices
  on shared operations matched. The entire
  shared price table agreed on 82.68% of
  requests. With all matches the rates were
  100.00%, 99.94% and 90.87%. All retained
  92.63% of previously invented functions.
  Different names for equivalent operations
  can change the expanded code, as can extra
  swaps of the operands.
* Deployment after installation took 90.54,
  91.14 and 91.12 CPU seconds, with 13.13,
  13.18 and 13.21 elapsed in table order.
  These sum over folds and average over
  changes. Single timing screen excluding the
  old policy, recognizing calls and installing
  the menu. No cost claim.
* This comparison assumes a familiar catalog.
  The source knew how to call the old machine.
  The pupil queried typed handles with unknown
  order and used a separate executor for their
  expansions. It restored the [portable
  model](traced-recovering-operations.md#the-public-transfer-procedure-reproduces-the-saved-policy)
  without new practice. No backward rules.
  Checked probes, handle assignments, swaps,
  repairs, invented code, aligned weights and
  all grades at 100k on excluded training
  sources. For unfamiliar additions see the
  [challenge tests](#learned-challenges-expose-unfamiliar-operations-on-this-panel).
* Registered in `16bc118b`. See
  `checkpoints/learning-value-20261221/`
  for `d28mk-views.json`, `d28mk-frozen.json`,
  `d28mk-results.json`, `d28mk.log`,
  `launch/d28mkbind.py`, `launch/d28mkrestore.py`,
  `launch/d28mkpilot.py`, `launch/d28mkgrid.py`,
  `launch/d28lwentry.py` and `launch/d28lwcell.sh`.
  2026-12-30 Pacific.

## Before connecting identification to policy restoration

* Expose the [planner](../experiments/diagnostic_queries.py)
  and stack binding rule together. Observe
  names and behavior on the old machine. A new
  machine supplies handles, input signatures,
  query access and an executor to compile
  a bound operation. Keep first and all matches,
  optional checks for unfamiliar operations
  and old menu order. Do not keep the old
  implementations in the plan. Leave existing
  search and restore behavior unchanged.
* Recreate the preceding changes. Require
  exactly the old query order and matches
  without challenges. Check the bound menus
  and replay portable restoration for every
  fold, including prices, bodies and repairs.
  Test unknown signatures, identical operations,
  swaps, constants, failed calls and unknown
  behavior. Confirm the guide example. No new
  grades or timing claim. Prefix `d28nh`.
  2026-12-30 Pacific.

## The public adapter reproduces the transferred policies

**100% agreement in replay.** The [public
adapter](../experiments/traced_fragments/rebind.py)
asked the same questions in the same order
and returned the same candidate names and
argument swaps as the [experiment](#a-learned-policy-survives-the-loss-of-operation-names).
With either the first match or all matches,
it recreated the menus, restored definitions,
repairs, model arrays and prices on the
held-out sources exactly.

* The old catalog supplies observations.
  Each new handle supplies input types, an
  executor and answers to the selected calls.
  These machines only had surviving operations.
  We disabled extra checks for novel behavior
  to match the experiment. Agreement here
  says nothing about impostors.
* The [guide example](../docs/GUIDE.md#move-a-stack-policy-when-operations-have-new-names),
  lint and focused planner, adapter, restoration
  and migration tests passed after adding a
  missing test failure message. Registered
  in `5ddba6ad`, code in `e5294cd2`. No
  new scores or timing. See
  `checkpoints/learning-value-20261221/`
  for `d28nh-results.json`, `d28nh.log`,
  `launch/d28nhgrid.py`, `launch/d28mkgrid.py`
  and `launch/d28mkbind.py`.
  2026-12-30 Pacific.

## Before moving a policy onto a machine with new functions

An [unfamiliar program](#learned-challenges-expose-unfamiliar-operations-on-this-panel)
can look like an old operation on the
questions used to identify it. A false match
only matters if the caller uses it. Test the
public [stack adapter](../experiments/traced_fragments/rebind.py)
end to end.

* Start from the [renamed machines](#a-learned-policy-survives-the-loss-of-operation-names)
  and their held-out generating sources. Keep
  the same surviving operations and swaps.
  Mix in all local inventions from the
  [short restart](traced-recovering-operations.md#a-teacher-without-task-history-improves-the-whole-job)
  that used these survivors and excluded the
  scoring sources. Include nullary functions.
  Check bodies and fit memberships. Shuffle
  handles using seed 368045 plus the machine
  draw and fold. Reverse each new binary
  signature with probability 50%. No filtering
  by match or usage.
* Use the first matching name for each handle
  and the first handle for each name. Compare
  no extra questions with the two public
  checks and the full original panel. Also
  skip the two checks when that first matching
  name already has a binding. Verify identical
  bindings to always asking both checks
  when recognition succeeds. Count distinct requests per
  handle, including those on failed matches.
  Report incorrect selected bindings against
  full responses. Distinguish rejection of
  each offer from selection for the final menu.
  The full panel is a reference for these
  inputs. A match might still behave differently
  on real tasks.
* Restore the same policy from the original
  demonstrations and prices. Use up to 100k
  attempts per repair and the same forward
  100k deployment. Reuse a deployment only
  for exactly identical menus and models.
  Compare to the earlier machine without new
  offers and to full-panel recognition. Check
  prices, answers and independent grades. Pair
  95% by changes of machine and generating
  sources. Keep the complete earlier deployment
  population unless a timeout requires a
  common exclusion.
* Expect two checks to remove at least 80%
  of selected false matches and restore at
  least half of any solve loss of one point
  or more against full recognition. Require
  a positive lower bound for improved solving.
  If no incorrect name is ever selected or
  the observed loss is small, still report
  query costs and changes in answers. No
  timing, dev or locked test. Prefix `d28nm`.
  2026-12-30 Pacific.

## Incomplete grade on a machine with extra calls

The no-check deployment for draw 990683
on fold 1 reached the grading safety limit
on `kodcode-Apps_13483_C@3`. The program was
returned but remains ungraded. Keep the
incomplete evidence. Apply the [registered
common exclusion](#before-moving-a-policy-onto-a-machine-with-new-functions)
to every deployment. Use the smaller payload
in the affected unfinished comparison and
check agreement on all completed rows of the
interrupted run. Keep all practice and
discovery unchanged. Coverage will be 99.95%.
See `checkpoints/learning-value-20261221/`
for `d28nmgrid.log`, `d28nm-990683-1-plain-out.json`
and `d28nm-990683-1-plain-out.rows.jsonl`.
2026-12-30 Pacific.

## Two checks recover the lost solves

![Checking a new operation](../reports/learning-value-20261221/checking-a-new-operation.png)

**The public adapter kept 65.44% solved
at 4.08% of the full panel's calls.**
Taking a match at face value solved 62.08%.
Two extra checks removed 83.47% of the
incorrect bindings selected for use. The
solve gain was **+3.36 points** [+1.92, +5.08]
with paired 95% intervals across generating
sources and machine draws. At 4+ it was
+4.99 [+2.66, +7.84]. Wrong submissions fell
by 0.73 points [−1.30, −0.25].

| How calls were identified | Panel calls | False accepts | Bad bindings | Solved | 4+ solved | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| First match | 1.97% | 35.81% | 3.09% | 62.08% | 41.70% | 15.95% |
| Two checks | 4.08% | 4.86% | 0.52% | **65.44%** | **46.68%** | 15.22% |
| Full panel | 100.00% | 0.00% | 0.00% | 65.41% | 46.56% | 15.18% |
| Before extra offers | — | — | — | 65.42% | 46.38% | 15.17% |

* 14.38% of offers had no match on the full
  panel. False accepts are among these
  offers. Bad bindings are among selected
  names. Returned actions directly named
  a bad binding on 5.28% of requests with
  the first match, 1.84% after checks. This
  excludes indirect use inside learned calls.
  Skipping checks for names already bound
  gave identical bindings while saving just
  1.69% of the checked method's calls.
* Compared with the full panel the checks
  gained 0.30% and lost 0.27% of requests,
  a net +0.03 points [−0.31, +0.53].
  On answers the full panel returned, 98.34%
  of action sequences and 96.18% of expanded
  programs matched with checks. Agreement
  on the panel need not hold on other inputs.
  These are call counts and matched forward
  attempts. We did not time the whole job.
* Verified the local learner's exclusions,
  signatures, swapped arguments, probe
  answers, selected bindings, demonstration
  replay, repairs, prices and independent
  grades. All complete rows of the
  [interrupted run](#incomplete-grade-on-a-machine-with-extra-calls)
  matched on rerun. Paired coverage 99.95%.
  No dev or locked test. Registered in
  `79a8ec64`, exclusion in `ec5466d1`.
  See `checkpoints/learning-value-20261221/`
  for `d28nm-views.json`, `d28nm-results.json`,
  `d28nmpaired.log`, `launch/d28nmbind.py`,
  `launch/d28nmgrid.py`, `launch/d28nmpaired.py`
  and `launch/d28mkrestore.py`.
  2026-12-30 Pacific.
