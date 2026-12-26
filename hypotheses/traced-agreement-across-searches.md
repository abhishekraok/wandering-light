# Do different search policies agree on the right behavior?

## Before comparing cheap answers, 2026-12-26 Pacific

[Retrying misses](traced-another-policy.md) added very
few answers. A much larger problem is a **wrong early
success**. In the [long deployment](traced-counterexample-teacher.md)
most of the advantage from learning came from choosing
between programs that all fit the shown pairs. A
[supervised selector](traced-behavioural-evidence.md)
using agreement among many fits from the same search
was unreliable. What if each policy gets just one vote?

Use the idea of [minimum Bayes risk selection by execution](https://arxiv.org/abs/2204.11454)
and [grouping generated programs](https://pubmed.ncbi.nlm.nih.gov/36480631/).
The searches are correlated and do not sample a posterior.
Start with a diagnostic that can fail even if we remove
the cost of training the other policies.

* Use only excluded **training** groups and the 50k
  reference jobs of the [shorter schedules](traced-counterexample-teacher.md#before-confirmation-on-excluded-training-sources).
  Each teacher had the same complementary groups available.
  Keep the full corrected student's submission if absent
  or if it came from the terminal join. Otherwise take
  that answer and the ordinary forward hits from the
  brief three-pass schedule, single 100k pass, single
  50k pass and brief schedule without correction.
  Compare the first three of these policies, using all
  seven schedules, and taking the first five or sixteen
  fits from the full student's single chart instead.
  Check parity against the original first submissions
  before using the single-chart trials.
* Each program votes for its answer on each of the same
  eight [fresh inputs](traced-behavioural-evidence.md).
  Use no grade at selection time. Pick the program with
  the most agreements with others, summed over probes.
  Undefined outputs get no matches. Also compare full
  output vectors, exact expanded tokens, one vote per
  distinct program and deferring unless another answer
  has a strict majority across entire vectors. Keep
  first on ties. Include win and loss rates, choices
  that a perfect grader could fix and longer problems.
* Report all forward hits as a generous diagnostic and
  limit extra votes to those already found by 512 or
  4096 forward attempts each. In the limited versions
  check only after the first answer, if it leaves room
  for the **entire** retry and probe allowance under
  the same cap. Charge one attempt per program and probe,
  and estimate the forward work of each unsuccessful
  retry too. We still need real execution and learning
  costs before making any efficiency claim.
* Predict an advantage for diverse searches over the
  first answer and over several alternatives from one
  chart. For a gain of half a point and higher 4+ in
  either limited comparison, or one point in the full
  comparison, try producing the votes with snapshots of
  a single learner, variations in price or previously
  fixed rules. Compare at actual CPU and elapsed with
  the one-answer learner and with allocating the work
  to the first search. Use source-paired intervals and
  require a positive lower 95% bound and a 4+ gain on
  independent fits before dev. No locked test.

Private evidence under `checkpoints/learning-value-20261221/`.
