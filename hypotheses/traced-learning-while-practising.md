# Can a cheap online learner make practice pay sooner?

## Before updating from counts alone

[Refitting the whole learner during
practice](traced-learning-before-finishing-practice.md#an-intermediate-fit-saves-attempts-but-takes-longer)
saved attempts and raised total elapsed time.
The important cost here is exploration. In
[one short job](traced-finding-an-output-transformation.md#prices-alone-tie-the-full-learner-on-reused-dev)
practice took about 61% of total CPU and the
final fit about 1.5%. Can an inexpensive policy
inside practice make better use of that budget?
Separate the learner that acquires examples from
the learner that uses them.

* Start with the ordinary primitive prices. Order
  the training sources by seeded shuffle (0), then
  refresh after 12.5%, 25% and 50% of sources.
  On verified first answers count primitive calls
  except reads. Add one vocabulary of prior mass
  with probabilities proportional to exp(−price/2).
  For the context version, also count calls for
  each combination of observed input types and
  output type on the first shown pair. Add one
  vocabulary of global probability mass. Use
  rounded clipped −2 log probability for search.
  No feature fit or function induction until the end.
* Keep the worker pool warm. Compare no change,
  global and contextual counts. Verify identical
  work on the shared start and exact reproduction
  by the no-change control, including the model.
  Apply the same full PCG fit with 96 functions
  to verified paths in original order. 100k
  lifted search with selective verification during
  practice, and 100k on **training tune** after it,
  with the ordinary 10% joins, delayed evaluation
  and call cache. No feedback during deployment.
  Check every grade independently. Record a first
  timing with warm builds and full costs.
* Predict the context learner reduces practice
  CPU by at least 5%, recovers more lessons and
  maintains tune accuracy. Advance either rule if
  it saves 5% practice CPU with no practice solve
  loss, at most half a point lost later and cheaper
  totals on both clocks, or gains a point on tune
  with positive 4+ and neither clock up over 3%.
  Require at most one point extra wrong. Refit
  survivors on excluded training sources before
  interpreting this as evidence of transfer. Test
  varying the order, and give the cheaper system
  extra deployment search to cover both clocks.
  No dev or locked test.

Local artifacts under `checkpoints/learning-value-20261221/`,
prefix `d28hg`. 2026-12-29 Pacific.
