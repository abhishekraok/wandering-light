# Can a learner verify its own work and ask for help only when uncertain?

## Before checking the teacher on completed training searches

**Testing a program is part of the price of learning it.** In the
[verified pass](traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost)
search accounted for 70.03% of practice CPU in `tlu0-split`.
Startup, loading, result handling and verification together took
the rest. Can the evaluator used to explore proposals supply a
cheap provisional label, and recognize when to ask for a stronger
check? A reusable lesson would be when it pays for a learner to
check and correct itself while doing ordinary work.

[Learning with weak and strong labelers](https://proceedings.neurips.cc/paper/2015/file/eba0dc302bcd9a273f8bbb72be3a687b-Paper.pdf)
and [selecting prediction services](https://proceedings.neurips.cc/paper/2020/hash/789ba2ae4d335e8a2ad283a3f7effced-Abstract.html)
motivate the division of work. Here the provisional labeler
can **abstain explicitly** when execution exceeds its resources.
Unlike [asking for one more example](traced-asking-for-feedback.md)
we keep access to exactly the training pairs already used to
teach from verified successes. No extra information is supplied
to search.

* Use only the frozen first submissions from the original
  100k training practice in `tlu0-split.rows.jsonl`. No tune
  examples or evaluation requests. Replay each whole program
  using the [bounded probe](../experiments/traced_fragments/probe.py)
  on all visible and withheld **training** pairs. The search VM
  enforces 2,048 fuel here, while the reference allows 100,000.
  This has [excluded working programs](traced-learning-from-callers.md)
  before. A missing or unsupported result is unknown. A completed
  disagreement is evidence of error. If all complete and agree,
  propose a positive label. Send only unresolved programs to the
  ordinary verifier. Also try checking only unresolved pairs
  there. Track rejection on shown pairs separately.
* Compare to accepting everything, accepting only sure successes,
  treating uncertainty as success, and using the reference for
  all first submissions. Measure recall of useful solutions,
  wrong admissions, unknowns, and agreement on the label for
  every returned program. Preserve the distinction between a
  submitted program and no program. Obtain reference grades
  only after saving the provisional decisions. Audit against
  the recorded grades independently. No timing claim from this
  diagnostic.
* Expect disagreement on fewer than 1% of labels with selective
  review, with fewer than 10% of submissions needing review.
  Require both to measure practice costs. Require **exact**
  agreement before calling this the same training experience.
  Any downstream difference in labels must be evaluated as
  a change of teacher. Practice labels are training data only.
  Keep the original independent grader and all its costs for
  every solver comparison. No dev or test. Evidence under
  `checkpoints/learning-value-20261221/`, prefix `d28k`.
  2026-12-28 Pacific.

## Asking about the ambiguous cases recovers all training labels

On the archived practice, 3.09% of submissions had an
unresolved execution. Other completed checks already ruled
out some of those programs. This left **1.60%** of submissions
requiring a decision. The ordinary verifier agreed with
the archived labels on 100.00% of submissions. All matched
the shown examples under that verifier.

| Training rule | Recall of correct programs | Precision of admitted programs | Agreement with ordinary labels |
|---|---:|---:|---:|
| Trust any submission | 100.00% | 79.17% | 79.17% |
| Accept only if every check completes and matches | 98.19% | 100.00% | 98.56% |
| Accept unless a completed check disagrees | 100.00% | 99.79% | 99.83% |
| Ask about ambiguous programs | 100.00% | 100.00% | 100.00% |
| Ask about ambiguous pairs | 100.00% | 100.00% | 100.00% |

Only 0.74% of pairs were unresolved, before skipping any
rejected programs. The remaining uncertainty includes both
good and bad submissions. This is empirical parity on one
search distribution. A disagreement between two interpreters
that both finish would be invisible to this rule.

Evidence under `checkpoints/learning-value-20261221/` includes
`d28k-provisional.json` recorded before regrading, the independent
decisions in `d28k-results.json`, and `launch/d28k.py` and
`launch/d28teacher.py`.

## Before measuring the cost of obtaining the same experience

* Repeat the complete verified practice and fit of a 96-function
  library with the [current schedule](traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost).
  Use 100k attempts, practice only on the training pool outside
  tune, and keep all returned programs, including rejected ones,
  for independent regrading. The principal variant asks Python
  only about pairs still needed for the shown or overall decision.
  Compare to ordinary grading, to asking about whole programs,
  and to just stopping ordinary execution at the first mismatch
  for each decision. Every variant still checks shown pairs.
* Rotate execution order across repeats and include startup,
  interpretation, slow checks, loading and fitting. Use medians
  of the sums of process CPU and elapsed per repeat. Outside
  these clocks independently regrade **every** submission
  with the ordinary verifier. Check identical programs, shown and
  overall decisions, search work, vocabulary and weights across
  all arms and against the original. Any discrepancies in labels
  must be investigated as changes of training experience.
* Predict at least 10% lower practice plus fit cost on both
  clocks vs ordinary grading, with exact parity. Require 5%
  on both and an advantage over simple early stopping for a
  follow-up on how to use the savings. No changes to deployment,
  no dev or test. Prefix `d28l`. 2026-12-28 Pacific.
