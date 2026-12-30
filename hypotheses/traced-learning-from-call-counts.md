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
