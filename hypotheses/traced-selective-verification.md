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

## Selective checks cut the cost of learning

| Source of training labels | CPU seconds | Elapsed seconds | CPU change | Elapsed change |
|---|---:|---:|---:|---:|
| Ordinary | 81.60 | 15.09 | — | — |
| Stop at a mismatch | 77.94 | 14.62 | −4.49% | −3.09% |
| Defer ambiguous programs | 65.72 | 13.01 | −19.46% | −13.78% |
| Defer just the necessary pairs | **64.18** | **12.73** | **−21.35%** | **−15.63%** |

These are medians of practice **plus fitting**, including
startup with cached native builds. Every submitted program
agreed on shown and overall correctness with a separate
ordinary replay. All non-time fields of all rows matched
the original, as did the functions and the fitted arrays.
The conditional policy still trains on exactly the verified
solutions. The gain mostly comes from cheaply certifying
programs that pass. Rejecting failures early helps much less.

See `d28l-results.json`, `audit-d28l0.json`,
`audit-d28l1.json`, `audit-d28l2.json` and
`launch/d28lgrid.py`, `launch/d28lentry.py` under
`checkpoints/learning-value-20261221/`.

## Before repeating the complete job through the public command

* Freeze the existing 100k practice, 96-function fit, both
  scheduling options and 400k traced dev deployment.
  Compare ordinary practice to the new training-only
  [selective verification](../experiments/traced_fragments/verification.py).
  Unlike the pilot, initialize the probe once before the fork.
  Neither the teacher nor the solver receives new examples.
  Keep ordinary grading throughout deployment. No search
  or model choice based on dev. No locked test.
* Use fresh processes, alternate order over repeats, include
  the cost of learning once plus one deployment and its
  grading. Compare medians and the range over repeats on both
  clocks. As before, use warm native builds. Separately
  report the incremental compile time on a cold build.
  Independently regrade all practice and deployment results.
  Check every search decision and fitted array against the
  original. The dev set has been used before.
* Expect identical 67.50% and a drop of at least 5% in
  both times. Require parity for an efficiency claim.
  If this works, test spending the savings on search at
  shorter budgets where ordinary search still improves.
  Earlier reports found [little benefit at 400k and above](traced-refining-examples.md#both-scheduling-changes-pay-for-the-verified-learner).
  Prefix `d28m`. 2026-12-28 Pacific.

## Before spending verification savings on new requests

How much practice feedback can the learner afford when an
extra search step still helps? Use the existing [short 50k
reference](traced-counterexample-teacher.md#repeated-timings-confirm-the-single-pass-at-50k)
on the folds of excluded training sources. This is a smaller
total budget than learning once and deploying at 400k.

* For each excluded source fold train the verified 100k learner
  on its complement both ways, with both scheduling options.
  Check for the same non-time practice rows, functions and
  parameters and regrade all submissions. For identical models
  use the **same** deployment measurement on that fold at 50k
  for both cost accounts. Charge practice and fitting in full
  once to each such deployment. Price 75k, 100k, 125k, 150k,
  200k, 300k, 400k, then double until exceeding the ordinary
  job on both CPU and elapsed. Use timings alone. Compare
  at the last affordable and first covering limits. Rotate
  order and use medians of the summed jobs as before.
* Primary comparison is the last affordable selective run vs
  ordinary at 50k. Paired 95% intervals resample source programs
  with all repeats together. Report 4+, errors, no answer and
  timing margins across repeats. Expect +0.50 percentage
  points or better overall. Only consider dev for a positive
  lower bound, nonnegative 4+ and at most 1.5 points more
  wrong. Use the most expensive tested increase that fits in
  every repeat for that decision too. This isolates what
  verification savings can buy for an otherwise identical
  training system. A cheaper teacher that requires no grades
  remains a separate control. Prefix `d28n`. No dev or test
  in this study. 2026-12-28 Pacific.

## Same dev answers with less verification work

![Selective verification on the complete dev job](../reports/learning-value-20261221/selective-verification.png)

**Use `--selective-verification` in offline practice.**
With both scheduling options already enabled, the complete
job fell by **10.08% CPU and 8.46% elapsed**. Across repeats
the reductions ranged from 9.64% to 10.66% for CPU and
7.58% to 8.78% for elapsed. The switch changes how the learner
gets its feedback. It preserves the ordinary deployment
grader.

| Step | Ordinary CPU s | Selective CPU s | Ordinary elapsed s | Selective elapsed s |
|---|---:|---:|---:|---:|
| Practice and fit | 81.96 | 62.90 | 15.13 | 12.74 |
| Deployment and grading | 100.37 | 100.79 | 13.80 | 13.79 |
| Complete job | **182.36** | **163.97** | **28.93** | **26.48** |

Each entry is a median. Fitting the same learner after
selective checks saved 23.26% CPU and 15.81% elapsed across
practice and fitting together. As well as deciding whether
to keep the submission, the public command records success
on the visible pairs. Counting uncertainty in either decision
puts 1.66% of submitted programs through some Python checks,
up from 1.60% for the overall decision alone.

The independent checks confirmed the original training and
deployment rows apart from time fields. The learned arrays
were identical, including failure estimates, as were the
functions. Thus dev solve rate remains **67.50%**, 4+
43.67%, wrong 22.33%. This verifies a saving on an already
measured deployment. It establishes no new solve gain.

**Warm builds matter.** Compiling the additional probe to
a discard destination separately took 1.79 CPU seconds and
1.87 seconds elapsed in the median. A fresh compile eats most
of the wall time saving for a single job. Cache builds when
comparing repeat use. The paired timings include warm build
lookup. The extra regrading audits sit outside the timings.

Use the [guide](../docs/GUIDE.md#resume-the-traced-learning-experiments)
and the [public implementation](../experiments/traced_fragments/verification.py).
Evidence under `checkpoints/learning-value-20261221/` includes
`d28m-results.json`, `d28k-provisional.json`,
`launch/d28public.py`, `launch/d28mgrid.py` and
`launch/plot-selective-verification.py`. 2026-12-28 Pacific.

## Does a cheaper verifier earn its place at all?

An even simpler learner skips verification during practice.
[Errors can teach useful operations](traced-learning-from-mistakes.md#rejected-programs-still-teach-useful-operations).
The earlier [comparison at full cost](traced-practice-horizon.md#more-search-narrows-the-gap-but-does-not-establish-a-match)
also changed the learning algorithm, practice depth and
search language. With the same practice trajectories and
optimizer, does filtering by a cheap correctness signal pay?

* Run the same 100k practice search on the same complements as
  `d28n` with **only the visible pairs**. Use the existing
  request projection and ungraded code in a single batch in
  original order. Fit the 96 functions and conditional prices
  from all submissions, ignoring correctness. Compare every
  expanded program, action and unit of search work against the
  selective teacher. Check the deployment through the usual
  independent replay. The control has no hidden labels,
  including during fitting. Separately assess the fraction of
  its practice submissions that would pass, agreement of
  invented functions and changes in deployed answers.
* Charge fresh practice, fitting and one deployment to each
  system, using the verified jobs measured in `d28n`. Freeze the
  largest selective limit fitting the 50k reference in every
  repeat, chosen on **both clocks only**. Test the ungraded
  control at that same limit and at multiples of 1.10, 1.25,
  1.50, 2, 3, 4 then double to the first cap covering the
  selective total on both clocks. If the same limit costs more,
  include 75% and halve further until affordable. Compare
  medians of summed folds, with timing margins by repeat and
  source-paired 95% intervals as before. A cap covering both
  clocks may also have higher accuracy than one strictly
  inside the budget. Report both. Verify an unchanged program
  and work count for each deployment repeat within an arm.
* Predict filtering helps only slightly at equal search.
  Require at least +0.5 points with positive lower bound
  and nonnegative 4+ against the first covering ungraded
  run to credit the external feedback. For preferring the
  grade-free learner require its last affordable run to beat
  selective, or to cost at least 5% less on both clocks
  with a paired lower bound above −0.5 points. Independently
  report changes in wrong answers. No tune or dev used for
  this comparison, no locked test. Prefix `d28o`.
  2026-12-28 Pacific.
