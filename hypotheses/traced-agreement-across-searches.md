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

## Voting fixes almost as many mistakes as it introduces

![Who benefits from agreement](../reports/learning-value-20261221/program-votes.png)

**No rule passes.** The first answer scores 75.69% on
excluded training groups. Among the five policies, giving
each alternative up to 4096 forward attempts raises that to
75.74% [change −0.30 to 0.43 points]. On 4+ steps it goes
from 60.96% to 61.24%. This comparison charges an estimated
31.02% more attempts even before paying for the independent
policies. It counts a full retry on misses. A shorter 512
allowance gives 75.79% [−0.15 to 0.38] for 8.01% more attempts.
Removing the limit on forward hits gives 75.50%.

With all policies and 4096 attempts the same rule gains
0.19 points [−0.14, 0.53]. It fixes 0.39% of the workload
and breaks 0.19%. The displayed rates round independently.
The best change among all settings and agreement rules was
also +0.19. When the alternatives come from one search,
the best possible selector could gain 3.99 points using
the larger candidate set. Voting by probe matches **loses**
0.19 points. There is more choice within a search, but
similar programs can repeat the same mistake.

All first submissions, grades and work match the earlier
archive. On the distinct programs needing a comparison the
bounded native probe replayed 99.41% on the shown pairs.
Every remaining mismatch was a refusal. It contributes
no fresh matches. Repeating with a veto on any such
comparison changes scores by at most 0.05 points. See
`launch/{mbr.py,mbrsens.py,behavioral.py}`,
`mbr-{vote,reject}.json`, `vh-proof.json` and
`audit-sfv50f*b50000.json`. This is a selection diagnostic.
No additional live search, dev or locked test.

## How much choice fits in the budget that improved dev?

Before reopening the question of a selector, 2026-12-26
Pacific. The [one-pass learner](traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
sometimes gives a wrong answer where the corrected
student would have given none. Could a second search
fix it? Use the corresponding **excluded training sources**
and charge for a complete deployment of the cheapest
alternative on every request. This includes the search
that fails to find an alternative, and any extra fit.

* Keep the primary one-pass 400k answers. Compare fixed
  search and a library-free policy fitted on the same
  practice programs, each at 50k. Include an early stop
  of the same learner at 50k for sensitivity. Use the
  repeated timings where available and the corrected
  learner's 50k job as the ceiling. Check larger recorded
  caps up to 400k and repeat with 200k on the main policy.
  Give the selector perfect knowledge of which alternative
  is right, for free. These are upper bounds for the named
  pairs of policies only.
* Separate repairs of wrong submissions from answering
  previously missed questions. Measure the price of a
  blind switch when both answer differently, the fraction
  of wrong submissions even in play and the accuracy
  among the disagreements that could change the grade
  needed to buy half a point. Compare to keeping the
  first answer and to submitting only on agreement in
  expanded code. Pair by source and check 4+ steps.
  Account for wrong answers and abstentions separately.
* Expect greater scope for repair with the more different
  fixed search. Look for at least a point of affordable
  repairs overall and on 4+, with a source-bootstrap
  lower bound above half a point overall. Require a
  feasible half-point gain at 75% accuracy on decisive
  disagreements before trying a learned choice rule.
  This is a screen, with no access to dev or locked test.
  Data from `sfr50-read.json` and `apc-proof.json` as
  [described earlier](traced-counterexample-teacher.md#one-pass-teaches-more-than-operation-prices).
