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
