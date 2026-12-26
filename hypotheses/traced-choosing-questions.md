# Which questions should the learner pay to answer?

## Before choosing a practice set, 2026-12-25 Pacific

[Shortening searches](traced-choosing-what-to-practise.md)
reduces training work. Another option is to leave related
questions unanswered so that other searches can go deeper.
Select **before** seeing a solution. Use only each batch of
training requests as it becomes available. The model must
still answer every request on the held-out split.

Try [experimental design](https://www.dbs.ifi.lmu.de/~tresp/papers/icml2006_actv.pdf)
for [a learner that estimates prices by ridge regression](traced-stream-statistics.md).
Let x be the shown-pair features with an intercept after
standardization on the available requests. Let M be the
inverse regularized sum of outer products of already
accepted training examples, with ridge penalty 16. For a
pool X the predicted reduction in summed variance if x
provides one label is

```
||X M x||² / (1 + xᵀ M x)
```

Greedily maximize that reduction over current requests,
updating M as if each selected question will provide a
label. After a batch, keep only *actual* successes in M.
This treats all labels equally. It ignores their number
of operations, policy errors and changes to the library.

* Also predict label availability and search work from
  past selected questions only, using linear ridge fits
  on the same features. Weight each estimated reduction
  by predicted success divided by predicted cost. Use
  attempts as the reproducible cost, clipped to 5% of
  the cap and above. Compare with using predicted yield
  per attempt alone, random selection, and reversing
  the variance criterion. Recompute weights between
  batches, with equal weights at cold start. Keep half
  of each batch, in arrival order. Try 75% as a secondary
  option for coverage. No source metadata in selection.
* First simulate selection on the existing forward
  [correction histories](traced-learning-from-corrections.md)
  with 50k attempts, using only the selected feedback for
  the next choice. Measure work, correct solutions and
  diversity of verified actions retained, including 4+.
  Validate the formula against direct inversion. The
  original search policies have seen the full prefix.
  Only live training can establish cost or transfer.
* Expect a better trade of work for information with
  cost-aware selection. Try the rules live on order zero
  if one saves 10% of attempts relative to random with at
  least as many verified solutions, or retains at least
  5% more distinct non-read primitive actions at equal
  selection rate. Compare to all questions with 50k
  attempts, and to equal shorter caps with similar
  measured work. Same initial uniform prices, doubling
  batches, growing vocabulary and backward steps only
  at deployment. All held-out questions at 10k and 50k.
  Keep selection, failed searches and verification on the
  bill. Check that selecting all reproduces every answer.
* Repeat survivors across orders if they save 10% on
  both clocks within half a percentage point of full
  training at 50k or gain a point at a cap with 4+
  improvement for at most half a point lost at the other.
  To credit selection require a gain over random and
  uniform shortening. Give the cheaper solver 25%, 50%,
  100% more attempts, then double until it covers CPU and
  elapsed. Check on excluded sources with refits and
  require a positive lower paired 95% bound at covered
  cost with better 4+ accuracy before any dev proposal.
  Keep the locked test closed.

Artifacts under `checkpoints/learning-value-20261221/` in
the main checkout.

## Replaying the training choices, 2026-12-25 Pacific

**Trading information against cost selects cheaper
questions without losing as much long-program coverage.**
It retains 54.81% of the verified longer solutions for
43.72% of the original attempts. Compared with random
selection it keeps more such solutions and spends less
work in every order. Predicted yield alone retains the
highest share of verified solutions but loses diversity.
Variance alone keeps the broadest set of operations.

| Practice rule | Fraction kept | Attempts | Verified | Verified at 4+ | Distinct operations | Distinct at 4+ |
|---|---:|---:|---:|---:|---:|---:|
| Random | 50% | 50.80% | 49.89% | 49.05% | 87.02% | 79.02% |
| Variance | 50% | 53.48% | 48.12% | 50.41% | 91.42% | 81.34% |
| Variance × yield | 50% | 43.72% | 52.85% | 54.81% | 87.23% | 77.62% |
| Yield per attempt | 50% | 42.87% | 53.19% | 46.65% | 83.38% | 71.04% |
| Reverse variance | 50% | 45.10% | 52.48% | 39.38% | 68.79% | 61.07% |
| Random | 75% | 75.95% | 74.80% | 73.70% | 95.37% | 90.75% |
| Variance | 75% | 77.39% | 73.84% | 81.37% | 96.09% | 92.65% |
| Variance × yield | 75% | 69.33% | 77.75% | 80.17% | 95.84% | 90.31% |
| Yield per attempt | 75% | 66.92% | 79.02% | 73.98% | 92.74% | 85.45% |
| Reverse variance | 75% | 69.74% | 77.75% | 74.82% | 87.54% | 83.05% |

Shares are relative to all practice in each order,
then averaged. Inlining the library makes distinct action
counts comparable across updates. Distinct operations
exclude reads. These results describe selection on old
searches, with **no** estimate of later solve rate.
The learner making each prior search had access to
all earlier solutions. For the selector the prior is
restricted to earlier *selected* questions. Predicted
success and attempt cost fractions each have a 5% floor
and 100% ceiling. The greedy update agrees with explicit
inversion on synthetic inputs.

Continue with all half-size rules and the 75% versions
of weighted, yield and random on order zero. Compare
with full practice, and with the live 20k, 25k and
30k uniform caps in [the earlier study](traced-choosing-what-to-practise.md).
Use the 50% weighted rule as primary. Keep the same
criteria. See `launch/{question_design.py,test_question_design.py,designstudy.py,designstream.py}`
and `qd1.json`.
