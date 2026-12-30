# Can a small teaching set rule out the easy wrong answers?

## Before choosing which examples a practice solver sees

The [one-pass learner](traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
checks practice answers on a larger exam than
the one used in its search. It discards many
plausible programs. [Including more cases
up front](traced-learning-from-corrections.md)
or [returning a counterexample](traced-counterexample-teacher.md)
can yield better demonstrations at a high
price. Can the teacher use the examples
it already owns to get a more informative
search with a **smaller** set of constraints?
Only the teacher constructing practice
problems gets this choice. The policy still
learns with the original question as input.
Deployment uses only displayed pairs.

[Pu et al.](https://proceedings.mlr.press/v80/pu18b.html)
suggest looking for examples that are hard to
predict from those already chosen. Use a
simple linear version. Give each pair a row
of features. Ask for a row with high residual
variance given the previous rows. With K the
Gram matrix of these vectors, the variance at
i given indices S is

    K[i,i] − K[i,S] (I + K[S,S])⁻¹ K[S,i].

This greedily increases log determinant.
The features summarize sizes, equality,
order and value relations as in the existing
[policy](../experiments/traced_fragments/policy.py).
Center inside each question and divide by the
standard deviation floored at 0.25. Add a
constant. Also try a cheaper representation
of each displayed pair from serialized length,
token repetition and overlap, with no parsing
or execution.

* First check the signal on incorrect practice
  proposals from the combined learner. Use
  `d28lp0-group` and verify the candidate
  programs on ordinary training data. Include
  a rejected early exit when present, otherwise
  a wrong submission. Require the candidate
  to pass the shown pairs. All scoring
  requests, including training tune, remain
  excluded. Select from the further **training**
  pairs alone in this diagnostic. The originals
  cannot expose these errors by construction.
  Never consult reference code or the identity
  of the mistaken program to select examples.
* Measure how often a randomly selected
  constraint, half the normal width, or the
  normal width would rule the program out.
  Use exact sampling probabilities without
  replacement and all pairs if there are
  too few. Compare to greedy selection in
  each representation, shortest and longest
  examples by joint string length, and taking
  the most unusual rows first without updating
  the residual. Prefer earlier positions on
  ties. Also compare cost proxies from the
  length of selected inputs and outputs.
  Check each greedy step by an independent
  calculation. Pair by source. This diagnostic
  cannot establish training efficiency or
  transfer to solving.
* Predict at least five points more rejections
  on the half-width exam with the policy
  representation than with random selection,
  with a positive lower 95% bound. To advance
  use the first representation clearing that
  requirement, preferring the cheaper one
  if within two points and requiring fewer
  characters at half width than random selection
  at full width. Test both widths live. Otherwise stop and reassess.
  A live test must reshuffle the whole
  teaching pool, verify every lesson on the
  entire original exam, charge selection and
  compare with uniform examples. No dev or
  locked test. Prefix `d28my`. 2026-12-30 Pacific.
