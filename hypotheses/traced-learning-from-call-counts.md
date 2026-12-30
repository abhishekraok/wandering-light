# Can a learner infer functions from an unordered list of calls?

## Before hiding the wiring

[Earlier work](traced-learning-shared-choices.md#more-examples-help-recovery-more-than-synthesis)
recovered shared choices from final answers
when the learner knew which calls supplied
which arguments. An execution profiler could
instead record **how often each function
ran** without capturing the data flowing
through a program.

Give the learner an unordered multiset of
anonymous function identifiers with input and
result types. Each name has one meaning across
programs, including literal constructors.
Show the external question and answer. Hide
operation names, all input reads, call order,
the result-producing call, and all connections
and intermediate values. For example a profile
may say an unknown unary operation ran twice
and an unknown binary operation once. Either
call could have produced the final answer and
both could have read the original inputs.
All observed calls must participate in a tree.
Do not assume different names have different
meanings.

### Look for all possible connections

* For each subset of calls, retain possible
  values and explanations. For a binary
  application, split its remaining subset
  between the arguments. An empty subset
  can read any original input of matching
  type, including repeated reads. Intersect
  the possible implementations for each
  anonymous name across all callers and
  revisit previous answers when a choice
  disappears. Retain the original
  [consistency relaxation](../experiments/shared_choices.py)
  on repeated names. A given assignment can now
  support many connections. The old rule for
  forgetting a caller by counting derivations
  need no longer hold.
* Use the same verified practice programs,
  names, external examples and excluded
  training sources as the wired comparison.
  Fit from separate files containing only
  the allowed observations. Try one example
  first, then additional examples only for
  unresolved calls. Compare with independent
  questions without shared identities,
  complete wiring, and excluding programs
  with a single call from teaching. Process
  shorter profiles first. Do not give the
  student source information. No deploy
  hints, dev or locked test.
* Use 1k attempted applications per caller
  as before. Also test 10k on the shared
  profiles. Discard incomplete charts, use
  no inference from exhaustion. Cap the
  subset chart at ten calls and report
  exclusions in coverage. Include every
  operation in scoring, even those in
  unprocessed profiles. Check synthetic
  ambiguities and compare to independent
  enumeration on small cases. Require
  retention of the true assignment
  everywhere. Freeze before revealing it.
* Predict at least 80% of calls recovered
  uniquely in the practice programs at 1k,
  and 70% in new profiles from excluded
  sources. This test of identity exposes
  anonymous names for scoring only, with
  unseen names unresolved. Without single-call
  lessons expect 50% on new profiles. If
  successful test the learned action prices
  on new synthesis without any profile.
  Prefix `d28jp`, seed 894191.
  2026-12-29 Pacific.

## Shared counts recover the meanings of most calls

![Operation recovery from a profile](../reports/learning-value-20261221/operations-without-wiring.png)

**On profiles from excluded sources, 95.69%
of calls had a unique implementation.** The
wired comparison reached 96.06%. Even without
any single-call lessons the profile learner
reached 95.40%. There were no incorrect
identifications. These are results on a
known candidate set with a consistent opaque
code per function. We do not yet have the
missing connections.

* In the main comparison the learner
  identified 88.92% of the distinct names
  seen in practice. Those names covered
  96.98% of practice calls. On excluded
  profiles 90.58% had all their operations
  identified. No examples from excluded
  programs were shown to the learner.
* Without sharing choices **between
  questions**, 17.69% of practice calls
  had unique answers. This comparison
  also lost the computational benefit of
  sharing. It exhausted the allowance for
  63.05% of programs, versus 3.87% with
  shared choices. The shared learner read
  21.81% of available examples and used
  8.53% of its application allowance.
  The wired learner used 2.15%. Ordering
  lessons by profile length also differs
  from that earlier run.
* No profile exceeded the chart size limit.
  Reconstructed all frozen decisions after
  checking typed profiles against the
  original verified searches and all source
  exclusions. Every finished chart kept
  the teacher's assignment, including at
  repeated calls. Independent enumeration
  of small synthetic programs reproduced
  the complete sets of expression trees.
* Registration `365b8e59`. See
  `d28jp-results.json`, `launch/d28jpbag.cpp`,
  `launch/d28jpengine.py`, `launch/d28jptoy.py`,
  `launch/d28jpteach.py`, `launch/d28jplearn.py`,
  `launch/d28jpscore.py`, `d28jptoy.log`,
  `d28jpteach.log`, `d28jp.log` and
  `d28jpscore.log` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Before training action prices without connections

An operation count is sufficient to fit the
[price model](traced-fitting-search-prices.md).
Can the learner deploy a useful search policy
without reconstructing any practice programs?

* Repeat the same training sources and 1k
  application allowance. Build the profiles
  directly and learn from them in a separate
  process. For a request, count all identified
  calls. Also try restricting to profiles with
  all calls known, and giving each ambiguous
  call uniform weight over its remaining
  options. When no evidence is available
  in the latter, use all operations with
  matching input signature. Compare with
  the same signature alone, with learning
  identities from multi-call lessons only,
  with wired and named prices and with
  no training. All price fits see the
  visible examples as features. The
  multi-call restriction applies to learning
  the dictionary only.
* Keep the primitive vocabulary fixed. Fit
  with the same optimizer and regularization.
  Reproduce the complete dictionary before
  grading. Check the wired and named control
  submissions and independently verify all
  grades. At deployment use the standard
  100k search without any hints. No dev or
  locked test. Pair outcomes by generating
  source and charge practice, producing
  profiles, decoding, fitting, deploying
  and grading. Use single timings as a screen.
* Seek a point over fixed with a positive
  paired lower limit, 70% of the gain from
  named primitive prices and a gap of under
  half a point to the wired model. The
  primary profile model uses all identified
  calls. If the learner transfers, ask
  whether it can induce a library by
  inferring the wiring as well. Prefix
  `d28jq`. 2026-12-29 Pacific.

## Learning from profiles in Python

The [runnable example](../docs/GUIDE.md#learn-from-unordered-call-profiles)
uses the [same choices interface](../experiments/shared_choices.py)
as the earlier learner. A result can now have
many producers. Different wirings of a fixed
assignment can explain the same answer, so
a count of derivations equal to the number
of assignments can hide excluded combinations.
Keep the profile until all its names are known.
This does not change forgetting for a given tree.

[Tests](../tests/test_shared_choices.py)
compare the learner with independent enumeration
of trees and assignments, including reuse of
inputs, repeated names, a supplied tree resolving
an earlier ambiguous profile, and a cap reached
before completion. This small Python implementation
takes arities. The native measurements above also
use types to skip applications and compare results.
2026-12-29 Pacific.

## Ambiguous calls teach useful search prices

![New solves from profiles](../reports/learning-value-20261221/learning-from-counts.png)

**Share credit.** When an identity was ambiguous,
splitting its vote equally across surviving
implementations gave 73.84% on excluded
training sources. This retained 92.22% of
the gain from operation names. It was still
0.34 percentage points [0.05, 0.68] below
learning with the original names. No wiring,
program or profile was supplied at deployment.

* The primary comparison used only uniquely
  identified calls. It gained 2.92 points
  [1.54, 4.31] over fixed and trailed
  reconstruction with wiring by 0.15 points
  [−0.29, 0.59]. It kept 66.67% of the gain
  from names, missing the 70% target. Using
  only the input types to distribute the
  votes fell to 63.86%, below fixed at 69.80%.
* In the secondary comparison sharing credit
  gained 1.12 points [0.49, 1.82] over the
  primary rule, 4.04 [2.67, 5.43] over fixed
  and 5.76 [3.42, 8.19] over fixed at 4+.
  It used 0.67% more CPU and 4.93% more
  elapsed than training with names. All
  methods used primitive operations only.
  With learning paid, fixed search at the
  same attempt limit was far cheaper.
* Used original inputs in their original
  order to compute price features, and the
  same seeded order as before to match
  implementations. Checked frozen menus
  before deployment, rebuilt prices, verified
  control submissions and independently
  regraded each deployment. Source-paired
  95% intervals. Single timings.
* Registration `67ea4b60`. See
  `d28jq-bills.json`, `d28jq-results.json`,
  `launch/d28jqteach.py`, `launch/d28jqlearn.py`,
  `launch/d28jqgrid.py`, `launch/d28jqscore.py`,
  `d28jq.log` and `d28jqscore.log` in the same
  directory. 2026-12-29 Pacific.

## Before giving the training budget to fixed search

Freeze the equal-credit profile learner and
100k limits for both practice and deployment.
Can the entire process beat running fixed
search longer? Include producing the anonymous
profiles and learning the identities. Use the
same excluded generating sources. Reproduce
the decisions from fresh practice and verify
all grades. Run each timed cell in its own
process.

* Rotate the order of the learner and fixed
  search. Start fixed at 350k. Compare the
  medians of sums across exclusions for both
  CPU and elapsed, including grading. Before
  analyzing solves, raise fixed to 400k, 500k,
  650k and then double until both clocks cover
  the full learner. If 350k already covers,
  check 300k, then 250k if needed. Use the
  least covering rung measured. Keep a lower
  rung as a sensitivity check when available.
* Require at least half a point at covered
  cost with a positive paired lower bound
  and no regression at 4+. Check the price
  in wrong answers separately. This compares
  to spending practice money on direct search.
  Retain names when available. Hiding information
  is an experiment about learning. No dev or
  locked test. Prefix `d28jr`. 2026-12-29 Pacific.

## Longer fixed search nearly closes the gap

![Charging the full cost of learning from profiles](../reports/learning-value-20261221/call-profiles-at-covered-cost.png)

**No clear solve advantage after paying for
practice.** At 100k, the profile learner
solved 73.84%. The least measured fixed
limit covering its full costs was 650k,
which solved 73.70%. The paired difference
was +0.15 points [−1.11, 1.41]. On 4+,
57.58% versus 58.01%, it trailed. Both
missed the target.

* The learner used 19.57% less CPU and
  5.39% less elapsed than fixed 650k.
  It also gave fewer incorrect submissions,
  19.14% versus 20.12%. At 500k fixed solved
  73.06% and gave 20.02% incorrect answers.
  Against that limit the learner saved
  2.40% CPU but used 13.55% more elapsed.
  We cannot claim cost coverage there.
* Repeated fresh practice, extraction,
  inference, fitting and deployment, with
  the order rotated against the first fixed
  comparison. The later limits were run
  after that sweep. Used medians of summed
  bills across excluded sources. Froze the
  limit on clocks, then analyzed scores
  with 95% intervals paired by source.
  Reproduced all submissions and verified
  grades independently.
* The initial comparison stopped on a
  difference in the bytes of serialized
  profiles. Their decoded contents and JSON
  matched. Continued checking the records
  directly, the surviving choices, weights
  and complete decisions. Registration
  `91a7b9e7`. See `d28jr-bills.json`,
  `d28jr-results.json`, `launch/d28jrgrid.py`,
  `launch/d28jrrepeat.py`, `launch/d28jrteach.py`,
  `launch/d28jrscore.py`, `d28jr.log`,
  `d28jrrepeat.log`, `d28jrscore.log`
  and the `audit-d28jr` records in the
  same directory. 2026-12-29 Pacific.

## Before inventing functions without knowing the connections

A profile tells the learner that a program
used operations A and B, but not whether
it applied B to the result of A. Can the
learner still discover a reusable composition?
This is different from recognizing that
the library already contains A and B.

### Reconstruct a compatible program

* Keep the frozen dictionaries and unordered
  profiles from the [price comparison](#ambiguous-calls-teach-useful-search-prices).
  Use the same subset chart again, now with
  all visible pairs at once. Keep every legal
  input read, including repeated reads. The
  new pass can choose a different tree but
  must use all recorded calls. Allow 1k
  candidate applications per program, also
  check 10k. Incomplete search supplies no
  wiring.
* First use only profiles with every name
  resolved. Separately allow ambiguous names
  to participate with all their surviving
  choices. Decode the least expensive
  expression by length of the emitted code,
  including stack access, with lexical ties
  by action name and input position. Reject
  inconsistent choices of a repeated name.
  If the program fails direct replay against
  the visible examples it cannot teach a
  function. Compare a rule that accepts only
  unambiguous trees, collapsing exchange of
  commutative operands and permutations of
  identical calls. Check the decoder by
  independent enumeration on small trees.
* Freeze all inferred programs before
  comparing to the original paths. Count
  recovery with and without commutativity.
  Check how often wrong connections change
  held-out answers, after all decisions,
  without feeding any result back to the
  learner. Induce the usual 96 functions
  from these reconstructions and measure
  what share of the original functions and
  their uses we get back, matching by
  definition. A different correct wiring
  could still be valuable.
* Expect at least 80% equivalent trees at
  1k with known calls, and 75% of functions
  recovered by definition. If either holds,
  try teaching a solver the new vocabulary,
  giving unresolved programs a voice through
  their original operation counts. Same
  training exclusions. No dev or locked test.
  Prefix `d28js`. 2026-12-29 Pacific.

## Reconnecting calls recovers an executable library

![Reconstructing programs and functions](../reports/learning-value-20261221/reconnecting-anonymous-calls.png)

**An unordered profile often suffices.**
With every name identified, the decoder
recovered 85.94% of the original trees up
to commutative exchange. It reproduced 83.33%
of the original library functions by definition.
Letting unresolved names take part raised
these to 90.82% and 86.11%, respectively.

* Including ambiguous names reconstructed
  a program on 96.34% of verified practice
  problems. The rest exhausted the application
  allowance. Exactly the same sequence of
  actions came back on 80.01%. The cost of
  reading an input from below another
  argument can break a tie even if both
  trees compute the same thing.
* Of reconstructed programs, 99.93% still
  passed held-out examples. Among those with
  genuinely different trees 98.73% passed.
  These are problems already solved by the
  teacher. Failure is possible even when
  every operation is identified. The learner
  received no held-out grades or examples.
* Requiring a unique tree left 79.38%
  reconstructed and no observed errors,
  recovering 74.31% of original functions.
  The broader rule restored definitions
  accounting for 91.21% of actual library
  uses in the original compressed training
  paths. Compared argument signatures and
  expanded bodies. Increasing the allowance
  tenfold lifted this use coverage to 93.43%.
* Checked cheapest code, ties, ambiguity
  and replay by independent enumeration on
  synthetic examples. Verified frozen
  dictionaries and regraded after saving all
  reconstructed programs. Registration
  `ff65be9c`. See `d28js-results.json`,
  `launch/d28jsconnect.py`, `launch/d28jstoy.py`,
  `launch/d28jsgrid.py`, `launch/d28jsscore.py`,
  `d28js.log` and `d28jsscore.log` in the
  same directory. 2026-12-29 Pacific.

## Before giving the solver an inferred library

A learner can compress the paths it recovered
from unrelated programs. Which uncertainty
matters more to subsequent synthesis, a missing
connection or a missing operation vote?

* Rebuild the profile learner, taking all
  surviving implementations through the
  1k reconstruction pass. Learn the same
  96-function library. Count compressed paths
  when a path survived. On failures distribute
  a vote across the remaining possibilities
  for each action exactly as in the
  [profile learner](#ambiguous-calls-teach-useful-search-prices).
  The main model thus sees both the inferred
  functions and the remaining evidence. Charge
  reading practice, producing the profiles,
  inference, replay, fitting and deployment
  including grading. No connections can reach
  the learner through teacher files.
* Compare allowing only known names, excluding
  failed reconstructions entirely, the price
  learner with no extra functions, original
  names and wiring with and without functions,
  and the wired anonymous library. Reproduce
  all control decisions. Regrade independently.
  Inspect scores on excluded training sources,
  source-paired 95% intervals and the 4+
  subset at 100k. Single timings pending
  a cost-controlled comparison.
* Expect a positive gain over the price-only
  learner, retention of at least 80% of the
  library increment over known primitive
  prices and a gap of at most half a point
  to the original library. If scores suggest
  a drop, inspect a matching control with
  identical price supervision and supplied
  connections. Prefix `d28jt`. No dev or
  locked test. 2026-12-29 Pacific.

## The inferred library recovers most of the library gain

![Teaching an inferred library](../reports/learning-value-20261221/teaching-an-inferred-library.png)

**Inferring the connections paid off at
equal attempts.** Profiles with action
prices solved 73.84% on excluded sources.
Reconstructing programs, learning functions
and keeping votes from unresolved profiles
raised that to 75.26%. The gain was 1.41
points [0.44, 2.42] overall and 3.23
[1.32, 5.23] at 4+. The original library
with all supervision reached 75.74%.

* The learner retained 90.63% of the
  original library increment over primitive
  prices. It trailed the original library
  by 0.49 points [−0.19, 1.18]. The two
  solved the same requests on 74.43% of
  the workload and agreed on success or
  failure on 97.86%. Reconstruction gained
  0.83% of requests and lost 1.32%. Identical
  submissions including blanks on 83.58%.
* Requiring known names reached 74.77%.
  Dropping unresolved trees entirely gave
  75.11%. The main learner's gain over
  dropping was 0.15 points [−0.25, 0.58].
  The earlier wired control did not use
  ambiguous calls and is not a clean test
  of whether hiding wiring helps.
* Versus using the original library, the
  full learner used 2.81% more CPU and
  21.43% more elapsed. Single timings.
  Retain names and trees when available.
  Rebuilt the profiles, dictionaries, chosen
  paths, libraries and fitted prices. All
  control submissions matched. Independent
  grading and source-paired 95% intervals.
* Registration `04497680`. See
  `d28jt-bills.json`, `d28jt-results.json`,
  `launch/d28jtlearn.py`, `launch/d28jtgrid.py`,
  `launch/d28jtscore.py`, `d28jt.log` and
  `d28jtscore.log` in the same directory.
  2026-12-29 Pacific.

## Before paying for reconnecting the programs

After the shared dictionary is frozen, each
profile can be reconstructed independently.
Use the same CPU allocation as search and
split these jobs across workers. Can learning
the library still help after funding longer
fixed search?

* Retain the original application cap,
  shortest-code rule, whole-program replay
  and voting on profiles without a tree.
  Compare serial and parallel reconstruction.
  Reuse the repeated, paid practice and
  profile extraction from the [previous
  sweep](#longer-fixed-search-nearly-closes-the-gap).
  Refit and serve in fresh processes rotating
  order. Include worker setup, inference,
  fitting and deployment grading on both clocks.
  Require identical paths, vocabulary, prices,
  submissions and independent grades.
* Begin a fresh fixed control at 650k.
  If it costs less on either clock than
  the parallel learner, use 700k, 750k, 800k,
  900k, 1M and then double until covered.
  If it covers by a wide margin, include
  600k. Compare medians of summed bills
  across exclusions. Use the least covering
  rung tested. Freeze on time alone before
  scoring. Also compare with the same
  100k limit after training from names
  and wiring on the same practice. This
  last comparison is at equal attempts.
* Seek a gain of half a point with a positive
  paired lower bound over fixed at covered
  cost, and no loss at 4+. Look for a saving
  in total elapsed with under 5% additional
  CPU versus serial reconstruction. Training
  exclusions only. Prefix `d28ju`.
  2026-12-29 Pacific.

## Learning from profiles beats longer search at covered cost

![Synthesis at covered cost](../reports/learning-value-20261221/cost-of-recovering-a-library.png)

**Reconstructing the library pays for this
workload.** From unordered anonymous calls
with signatures and visible examples the
parallel learner solved 75.26% on excluded
sources. Spending the training budget on
fixed search gave 73.70%. The difference was
+1.56 percentage points [0.19, 2.96].
At 4+ steps the comparison was 60.81%
versus 58.01%, +2.81 points [0.29, 5.31].
Wrong submissions fell from 20.12% to 18.02%.

* The first fixed limit of 650k covered
  the learner with 100k in practice and
  100k at deployment. The learner used 18.04%
  less CPU and 3.72% less elapsed. The elapsed
  margin was below 1% in the closest repeat.
  Parallel reconstruction saved 10.39% of
  serial elapsed and added 1.46% CPU.
  Paths, dictionaries, libraries, weights
  and submissions matched serial inference.
* With the original names and wiring the
  learner solved 75.74% and gave 17.29%
  wrong answers. Recovering the connections
  used 4.23% more CPU and 8.93% more elapsed.
  Keep the original programs when available.
  This comparison shows what is possible
  with less supervision. Training still uses
  the teacher's successes and assumes that
  a small menu includes the true functions.
* Reused and charged the earlier repeated
  practice and extraction. Repeated fitting,
  fresh deployment, fixed search and grading.
  Chose the limit from median summed costs
  on both clocks before scoring. Verified
  all grades independently. Intervals pair
  by generating source at 95%. These training
  exclusions are reused across hypotheses.
  Registration `104b75e6`. See
  `d28ju-bills.json`, `d28ju-results.json`,
  `launch/d28julearn.py`, `launch/d28jugrid.py`,
  `launch/d28juscore.py`, `d28ju.log`,
  `d28juscore.log` and the `audit-d28ju`
  records in the same directory.
  2026-12-29 Pacific.

## Before erasing all call signatures

Could summaries from an external profiler
teach the same solver if they never recorded
any argument or result types, even the
number of arguments? Keep just an unordered
multiset of identifier counts per program
and its visible examples. Count literal
constructors. Omit every input read. This
requires a common identifier across programs
and observations of all calls in a single
expression.

* Use the same excluded training sources,
  practice profiles and shuffled examples.
  Write a separate file after erasing
  all type hints, pooling identical opaque
  names and sorting by opaque identifier.
  Compare to providing arities only and
  the full typed profile. The learner knows
  candidate functions and how to execute
  them. Their connection to the identifier
  space remains hidden.
* In the subset chart let a candidate decide
  how many argument subtrees to try. Partition
  the remaining calls among them, enforce
  that every call participates and check
  that original inputs and intermediate
  answers match what each candidate consumes.
  Require only the final answer at the root.
  Retain the same shared propagation and
  budgets of 1k and 10k applications per
  caller, plus the check excluding single-call
  lessons. Retry no exhausted charts. Check
  every original assignment after freezing,
  test different arities against independent
  enumeration, and reproduce the typed control.
* I expect most of the cost to move to
  early calls, before the learner has grounded
  common operations. Seek at least 70% exact
  identification on excluded calls at 1k
  and 85% at 10k. Report whole profiles and
  multiple-call lessons separately. If either
  works, test whether this weaker information
  can still teach a solver. No dev or locked
  test. Prefix `d28jv`. 2026-12-29 Pacific.

## An expensive lesson can lower total work

![Learning from anonymous counts alone](../reports/learning-value-20261221/allowing-expensive-examples.png)

**With no signatures at all, 95.25% of
calls on excluded sources were identified**
at 1k, versus 95.69% with types. This
includes 95.69% of calls in longer programs.
All operations in a program were identified
on 89.67% of excluded profiles. Increasing
the limit to 10k bought little at 95.37%.
The learner receives a fixed menu of
executable candidates and consistent
anonymous identifiers.

* Omit the single-call lessons and the
  result changes sharply. At 1k every
  eligible chart exhausted its budget.
  Recovery fell to 0.00%. At 10k it rose
  to 95.08%, including 95.51% within
  multi-call programs. Total attempted
  applications **fell 35.75%**. This
  held at every exclusion, saving 32.45%
  to 39.04%. Only 8.64% to 10.43% of
  eligible programs needed over 1k.
  Spending unevenly may have allowed
  earlier lessons to constrain later ones.
  This is a comparison of execution counts
  under different per-program caps.
* With single-call lessons at 1k, 85.14%
  of distinct identifiers seen in practice
  were uniquely identified. 96.61% of
  practice calls used these names. The
  learner used 11.54% of its application
  budget and 22.19% of available examples.
  Giving arities alone reduced the work
  to 8.94% and lifted identification on
  excluded calls to 95.66%.
* Separate serialized observations and
  processes for each condition. Checked
  the true assignments after freezing,
  including every completed chart.
  Reproduced the typed control exactly.
  Independent enumeration and the chart
  gave the same trees on small mixtures of
  candidate arities, including constants.
  Registration `67d92d15`. See
  `d28jv-results.json`, `launch/d28jvbag.cpp`,
  `launch/d28jvengine.py`, `launch/d28jvtoy.py`,
  `launch/d28jvteach.py`, `launch/d28jvlearn.py`,
  `launch/d28jvscore.py`, `d28jvtoy.log`,
  `d28jvteach.log`, `d28jv.log`,
  `d28jvscore.log` and the `d28jv` frozen
  dictionaries in the same directory.
  2026-12-29 Pacific.

## Before learning a library from counts alone

Can the learner transfer what it discovered
without signatures to solving new requests
without any profiles? Remove signatures
for both discovery and reconstruction.
The solver still knows the input conventions
of its own candidate functions.

* Give the trainer only external examples
  and opaque counts. Repeat with arities and
  the typed control. Use 1k applications per
  caller in discovery and again in recovery,
  with a secondary comparison allowing 10k
  for discovery alone. Keep the previous
  criteria for accepting programs. With no
  reconstruction give each call a vote
  divided among its remaining choices. An
  unconstrained name can use the full menu
  when its signature is hidden. Also fit
  from votes alone under the same omissions.
* Refit at each training exclusion. Require
  identical choices to the frozen dictionaries
  and reproduce the earlier typed result.
  Run the original learner, the typed price
  learner, and the fixed search at the same
  100k attempts. Regrade independently and
  use 95% intervals paired by source. Compare
  full costs descriptively pending repeated
  timing. No dev or locked test.
* Expect the 1k learner with no signatures
  to retain at least 85% of the original
  library learner's solve gain over fixed,
  and to exceed voting alone by half a point
  with a positive paired lower bound. Track
  the 4+ subset and wrong submissions. Prefix
  `d28jw`. 2026-12-29 Pacific.

## Counts and answers can teach a solver

![Learning a library with no signatures](../reports/learning-value-20261221/a-library-without-signatures.png)

**The inferred library preserved 87.70% of
the solve gain from the original programs.**
Knowing how often each anonymous function ran,
with external examples and a common menu of
candidates, raised solves from 69.80% for fixed
search to 75.01% on excluded training sources.
Using counts to learn prices alone gave 73.75%.
The library increment was 1.27 percentage
points [0.29, 2.26], rising to 2.67 points
[0.84, 4.57] at 4+ (60.11% versus 57.44%).
Wrong submissions fell from 19.05% to 18.22%.

* Revealing arities gave 75.21%, full types
  gave 75.26%, and the original names and
  wiring gave 75.74%. The counts learner
  lost 0.73 points [0.05, 1.44] to the
  original. It used 4.73% more CPU and
  9.77% more elapsed on the full job.
  Use the original programs when available.
* Spending up to 10k per lesson to recover
  names before the same 1k reconstruction
  gave 75.21% and 60.81% at 4+. The overall
  gain over 1k was 0.19 points [−0.05, 0.48].
  Only 1.12% of submissions changed between
  full types and no types at 1k. The typed
  control reproduced the original decisions.
* All comparisons use 100k search attempts.
  Single timings. Only the earlier typed
  comparison has established an advantage
  against a longer fixed solver at covered
  cost. Reproduced the frozen dictionaries,
  paths and models, checked all exclusions
  and regraded independently. Source-paired
  95% intervals. Registration `225635f4`.
  See `d28jw-bills.json`, `d28jw-results.json`,
  `launch/d28jwteach.py`, `launch/d28jwconnect.py`,
  `launch/d28jwlearn.py`, `launch/d28jwgrid.py`,
  `launch/d28jwscore.py`, `d28jw.log` and
  `d28jwscore.log` in the same directory.
  2026-12-29 Pacific.
