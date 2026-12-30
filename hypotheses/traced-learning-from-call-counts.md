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
