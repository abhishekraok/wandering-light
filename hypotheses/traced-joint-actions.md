# Can search learn that some actions belong together?

## Before fitting, 2026-12-21 Pacific

Our [price model](traced-counterexample-teacher.md) learns
the frequency of individual actions conditional on the
request. It might find two different algorithms plausible,
assigning a low cost to hybrids that rarely work. Try
learning the distribution of a whole solution. Related work
on [learning context for code](https://proceedings.mlr.press/v48/bielik16.html)
and [bottom-up search](https://arxiv.org/abs/2203.10452).
Local context was [expensive](traced-expression-grammar.md).
A single shared choice for the entire solution might be
an affordable source of context.

* Learn a small mixture of action distributions from the
  verified, compressed training solutions. Fit a departure
  from the conditional logits for each component and a
  distribution over components given the question. The
  probability of a path, conditional on its length, is
  the average product of action probabilities weighted by
  the component probabilities. Use two, four or eight
  components, with shrinkage toward the original prices.
  Try with and without conditioning the mixture weights on
  the question. Exclude reads as in the original model.
  No new search or synthetic labels for learning. Also
  test a simple alternative using the co-occurrence of a
  predicted action and its neighbors in the action counts.
  Compare held-out path log likelihood across source groups
  within training. Do not select on dev.
* At search time use the cheapest complete encoding across
  a small menu of price tables, charging for selecting a
  table once. Approximate the log sum by its largest term.
  Keep the combined table of discovered values and the
  original attempt cap. Each candidate gets executed at
  most once across tables. The first representative of a
  column can cost more under another table. Keep this
  compromise explicit. Leave the final joins with their
  original operation price. Inspect work contributed by
  each table. Verify repeated identical tables against the
  usual solver for path, work, and grade.
* Include the ordinary model, a single predicted component,
  all components collapsed to a single word distribution,
  and equal-probability or permuted alternatives for any
  winner. For a menu keep the original and up to three
  high-weight components. Try bias zero, twice the
  negative log of the component weight, or a flat two.
  Try scaling deviations by half or leaving them intact.
  Match training labels, penalties, schedule and inference
  costs in the comparison to shuffled controls.
* Predict a reduction in held-out path loss, especially on
  longer expressions. Test tune at 10k and 50k attempts
  with delayed evaluation, cached calls, lifted functions
  and 10% joins. Advance for at least one percentage point
  in either, positive 4+ there and no loss above half a
  point at the other, or 15% lower CPU and elapsed and
  equal or higher scores. To credit mixtures, require a
  lead over the best single table. Give cheaper controls
  25%, 50% or 100% more search until both clocks cover.
  Repeat close timings in rotated order. Require positive
  intervals on held-out source groups and independent
  regrading before registering dev. Include learning in
  first-use costs. No training on tune or dev. No test.

Evidence and experimental sources in
`checkpoints/learning-value-20261221/` in the main checkout.
