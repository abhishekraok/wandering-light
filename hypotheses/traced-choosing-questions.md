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
