# When can a solver treat input values as names?

## Before replacing elements with arbitrary names

**Can the same program explain the examples when
the elements have no arithmetic meaning?** A
permutation of the names should commute with
reversing a list. Reversal even commutes with
a substitution that makes previously distinct
elements equal. Deduplication can satisfy the
first property and violate the second. Sorting
an integer list can commute with an increasing
renaming, and fail for other permutations.

These tests draw on [parametricity](https://www.research.ed.ac.uk/en/publications/theorems-for-free/)
and the distinction between
[renaming and permutation](https://gabbay.org.uk/papers/nomrs.html).
Here we have neither types that guarantee the
law nor a proof. [Predicting new labels](traced-predicting-new-examples.md)
previously led to a poor trade. Instead of
predicting the output on a changed example,
ask if there is a way to **read back** the
observations from a run on arbitrary names.

* Use the previously graded alternatives in
  [the behavioral study](traced-behavioural-evidence.md).
  Check the source exclusions and the independent
  training tune. Use up to eight submissions in
  the first 4096 attempts after the first fit,
  and separately truncate to 512. Keep misses
  and non-list problems. Leave all scalar
  operands fixed. Replace all integer leaves
  of list arguments by fresh small integers.
  Test equality-preserving injective renaming
  (primary), giving every position a distinct
  name even for equal elements, and increasing
  renaming. Also try treating scalar inputs as
  names alongside list elements.
* For each test, use two independently ordered
  label sets. A candidate passes if replacing
  each output name with the corresponding
  original value recovers every shown output.
  Also allow every output to stay unchanged,
  for properties such as length. Require the
  same choice of interpretation across examples
  and both label sets. Check definedness alone
  as a control and report wiring alone too.
  Validate the original submissions on the
  shown examples. Keep all hidden feedback
  out of the computations and choices.
* For each law compare the earliest passing
  submission, falling back to first on no pass,
  with the original first and the reverse rule.
  Report solve, wrong, 4+, recoveries and
  regressions, and precision when first fails
  the law and a later program passes. Pair by
  generating source. Measure the fraction of
  uncorrected errors for which a correct passing
  program was available. Test the actual law
  on synthetic examples of reversal, sorting
  and deduplication first.
* Expect 60% precision on changes in correctness
  and at least 0.50 points gained on training
  exclusions. Take a law to a charged search if
  it achieves both, beats the definedness rule
  and gains on tune too. Otherwise examine
  whether the laws can teach a cheaper
  representation of a new problem.
  No dev or locked test. Seed 894204.
  Prefix `d28jj`. 2026-12-29 Pacific.

## Renaming elements helps on a narrow set of mistakes

![Choosing a program by relabeling](../reports/learning-value-20261221/answers-under-renaming.png)

**A useful check when it changes correctness,
too few opportunities to recommend it as a
selector.** The primary rule was right on
69.23% of changes in correctness, within
a 4096-attempt window. It raised solve by
0.24 points [−0.10, 0.59]. This misses the
target before charging for looking at more
answers. Even perfect choice when the first
answer failed this check could add only
0.44 points.

| Choice | Training exclusions | Wrong | 4+ | Short window | Tune |
|---|---:|---:|---:|---:|---:|
| First | 75.69% | 16.46% | 60.96% | 75.69% | 73.88% |
| Rename elements | 75.94% | 16.22% | 61.10% | 75.99% | 74.23% |
| Name each position | 75.94% | 16.22% | 60.96% | 76.04% | 74.23% |
| Preserve numeric order | 75.74% | 16.42% | 60.81% | 75.79% | 74.57% |
| Include scalar inputs | 75.26% | 16.90% | 60.96% | 75.55% | 74.57% |
| Require reading back names | 75.94% | 16.22% | 60.96% | 75.89% | 73.54% |
| Require successful execution only | 75.65% | 16.51% | 60.96% | 75.69% | 73.88% |
| Prefer a failed test | 73.94% | 18.22% | 60.25% | 74.72% | 72.85% |

* Renaming changed the choice on 1.32% of
  requests and got 77.78% right there. A
  correct passing alternative existed for
  10.42% of all unresolved requests including
  blanks. Often the original mistake passed
  too. The 512-attempt window did best with
  a name per position (+0.34 points [0.09,
  0.64]), tying on tune. Secondary comparison.
* The initial synthetic test passed macro
  names directly to the interpreter. Expanding
  them fixed it. The fast probe then refused
  0.55% of original submissions on at least
  one shown example. Returned values always
  matched. Replayed all submissions and
  substitutions with the grading interpreter.
  All original shown outputs reproduced.
  No changed inputs used grading feedback.
  The first contrast check caught reversed
  subtraction. Recomputed with the indicated
  rule minus the first fit.
* Registration `d3c8d045`. See `d28jj-checks.json`,
  `d28jj-results.json`, `launch/d28jjexpanded.py`,
  `launch/d28jjreference.py`, `launch/d28jjpaired.py`,
  `d28jj.log`, `d28jjtrial.log`,
  `d28jjreference.log`, `d28jjscore.log`
  and `d28jjpaired.log` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Before synthesizing in a space of names

Can a change of representation **create**
correct answers missing from the existing
search? If a list of votes maps to its most
frequent element, the voters' names need carry
no numerical information. Replace distinct
elements with unrelated IDs, consistently
across arguments of each example. Repeated
examples with the same equality pattern can
then become one constraint. Search has less
evidence about arithmetic and can also learn
the wrong problem.

* Use the 100k one-pass PCG policies with
  [the original learned library](traced-learning-shared-choices.md#recovered-functions-can-teach-a-solver-without-hints-at-deployment),
  lazy execution and 10% joins on training
  exclusions. Reproduce the original answers
  and attempts. No indexed or affine stage.
  Price on the original examples throughout.
  Separate the grades from the choices.
* Keep scalar arguments fixed. Per example
  assign IDs to distinct list elements in
  order of first use, drawing from a common
  shuffled palette per request. If every
  output leaf appears among those elements,
  substitute its ID too. Otherwise try
  leaving the goal invariant. Reject a
  hypothesis if identical changed inputs
  require different outputs. Prefer the
  substitution if both work. Deduplicate
  the synthetic examples and keep the
  original search on ineligible inputs.
* Compare using only the renamed examples,
  appending those that fit the solver limit,
  and appending just the one with the most
  distinct elements. Also append increasing
  renamings, or just repeat the original
  constraints as a control. For the changed
  examples alone, require replay on the
  original shown examples before submission.
  Treat a failed replay as abstention. Keep
  the program itself in the evidence. Verify
  all grades. Separately report where a new
  answer fixes an error, fills a blank, or
  displaces a correct program. Measure the
  most this could add if the learner could
  anticipate the right transformation.
* Expect at least 1.00 point available
  from an added naming constraint and a
  positive net effect for appending just
  one. Try learning when to impose a
  constraint if the available union of
  new solves across changed inputs reaches
  1.00 point. Try a charged confirmation
  for an unlearned rule if it gains 0.50
  points and improves 4+. Single-run
  opportunity check. No tuning, dev or
  locked test. Seed 894204, prefix `d28jk`.
  2026-12-29 Pacific.

## Changing the examples costs more answers than it adds

![Searching with arbitrary names](../reports/learning-value-20261221/searching-with-names.png)

**Stop before learning a selector.** Perfect
choice between the original search and all
the changes could gain just 0.68 percentage
points, equivalent to 2.81% of unresolved
requests. None filled a blank. One extra
example repaired 0.54% of requests and
lost a previously correct answer on 12.57%
of requests. The paired
change was −12.03 points [−13.85, −10.25].

| Constraints | Solve | 4+ | Wrong | Repaired | Lost |
|---|---:|---:|---:|---:|---:|
| Original | 75.74% | 61.52% | 17.29% | 0.00% | 0.00% |
| Repeat original | 75.74% | 61.52% | 17.29% | 0.00% | 0.00% |
| Add one renaming | 63.71% | 46.63% | 21.14% | 0.54% | 12.57% |
| Append renamings | 60.45% | 42.98% | 17.49% | 0.49% | 15.78% |
| Append increasing renamings | 58.99% | 38.62% | 17.39% | 0.44% | 17.19% |
| Only renamed examples | 59.77% | 42.28% | 15.64% | 0.34% | 16.32% |

* Even when each output item could be
  read as a name, adding one constraint
  recovered 0.29% and lost 4.43% of
  all requests. Holding outputs fixed
  accounted for the remaining changes.
  Those rules applied to 14.27% and
  27.67% of requests respectively.
  Where the renamed version applied,
  deduplication saved just 7.70% of example
  rows. The original examples vetoed a
  proposed answer on 4.53% of all requests.
* All original programs, attempts and grades
  reproduced. Repeating the original constraints
  changed no submissions. Independent grading
  of all submitted programs agreed. Paired
  95% interval by generating source. No
  timing claim. Registration `e4f9589c`.
  See `d28jk-deploy.json`, `d28jk-results.json`,
  `launch/d28jkentry.py`, `launch/d28jkgrid.py`,
  `launch/d28jkscore.py`, `d28jk.log`,
  `d28jkscore.log` and the `audit-d28jk`
  records in the same directory.
  2026-12-29 Pacific.
