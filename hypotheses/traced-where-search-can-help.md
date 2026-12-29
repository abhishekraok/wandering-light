# Where can learning change the answer?

## Before accounting for unresolved requests

The [conditional](traced-combining-partial-solutions.md#conditional-search-falls-just-short-at-covered-cost)
and [aggregate](traced-learning-from-totals.md)
experiments rely on reaching a particular kind
of unanswered question. Before building another
solver, check how much error and search actually
belong to such cases, and what a change in
learning or computation could plausibly buy.

* On the excluded training sources use the
  100k one-pass learner with 10% indexed reserve.
  Compare its submissions to ordinary search by
  the same model at 100k and 400k, fixed search
  before practice and the staged corrected models
  at 100k, across their saved orders. These
  archives have different bills. Ask which
  mistakes and blanks have a known repair,
  which changes introduce errors, and how
  much depends on just the order of practice.
  Check alignment, verification and exclusions.
  Do not search over the evaluation data or fit
  any predictor.
* Use only displayed inputs and outputs to
  identify groups. Split first by constant
  results, otherwise by integer, flat list or
  structured answers. Record which list answers
  have the length of some input list, which
  vary in length, and which contain only items
  drawn from the inputs. Track the fraction of
  errors that appear before 1%, 10% and half of
  the original attempt limit. Account for
  attempts and execution costs of correct, wrong
  and missing submissions, as well as gains
  within 4+. Grade changes and combine different
  programs only after deciding which groups to
  compare.
* For a measure of ambiguity independent of
  outcome, run every distinct proposed program
  on shared probes formed by holding one input
  role fixed and replacing the others by those
  from another shown example. Use cyclic pairs
  and skip already shown inputs. Record variation
  on common, defined probes and separately where
  execution is undefined. Agreement does not
  imply equivalence. Use neither requests from
  another source nor hidden inputs for probes.
* Predict that more than half the unresolved
  requests already have a visible answer, while
  blanks consume more attempts. Prioritize a
  new plan family for at least one point of
  blanks with common observable structure.
  For repairs, prioritize a signal if the
  alternatives include at least one point of
  correct replacements for existing wrong
  answers on cases with observable disagreement.
  Measure the downside of selecting a different
  program. Training diagnostics only, no dev
  or test. Evidence in the main checkout under
  `checkpoints/learning-value-20261221/`, prefix
  `d28ff`. 2026-12-29 Pacific.
