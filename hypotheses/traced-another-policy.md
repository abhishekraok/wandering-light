# When is a different search worth more than a deeper one?

## Before comparing retries on misses, 2026-12-25 Pacific

A long search can be stuck because it assigns implausibly
high prices to useful actions. A learner changes those prices
throughout its life. Can it reuse a different estimate to
get past an impasse without paying for a second training run?
This combines [algorithm portfolios](https://www.cs.cornell.edu/gomes/pdf/2001_gomes_ai_portfolios.pdf)
and [snapshot ensembles](https://arxiv.org/abs/1704.00109).
In contrast to choosing a program by agreement, take
the first submission, even if wrong. No grading feedback
or training updates at deployment.

1. Estimate the opportunity on **tune** from the existing
   [practice](traced-choosing-questions.md) trials. Cap the
   combined attempts at the ordinary limit. First allow
   50k then, only if no program is returned, restart with
   50k and prices and functions from another order.
   Compare with the ordinary 100k search using the original
   learner. Also check 10k + 40k, 20k + 80k, 100k + 100k
   and 200k + 200k where complete, and allocate the larger
   part first as a control. Prioritize the random half
   (independent subsamples) and uniform 25k practice
   (same requests). Include the information and weighted
   halves. Average both possible alternative orders per
   initial order. Compare to restarting with the identical
   learner and to the gain an oracle could get by
   replacing wrong answers too. Check total attempts and
   report estimated solver CPU including the restart.
   A second training run is **not free**. This diagnostic
   counts search only. No claim about total cost from it.
2. Predict a gain for independent subsamples on misses,
   larger than for changing just the order. If we get at
   least one point overall with higher 4+ at a cap, or a
   half point with solver CPU no higher, try buying
   diversity without extra searches in training. Use an
   earlier snapshot of the same stream or reweight the
   very same submitted paths with a bootstrap. Consider
   serving two independently selected halves whose
   total training budget matches one pass. Test ordinary
   prices and early snapshots separately. Stop the
   portfolio if it depends on recognizing wrong answers.
3. For any live candidate keep the same combined
   allowance and charge all training, discovery, startup,
   restarts, failed searches and grading. Repeat with
   independent source splits. Allow the cheaper method
   25%, 50%, 100% more attempts, doubling further to
   cover CPU and elapsed. Require a positive lower paired
   95% bound by source, better 4+ and no higher costs at
   a registered cap before dev. Never fit on tune, dev
   or the locked test.

Private scripts and artifacts under
`checkpoints/learning-value-20261221/` in the main checkout.

## Retrying only after a miss fails on tune, 2026-12-25 Pacific

![Changed outcomes using a different learner](../reports/learning-value-20261221/retry-misses.png)

**Keep a single longer search.** Two independent half
allowances recover some correct answers. They also commit
to wrong answers early. The largest change in favor of
any split is +0.34 points [−0.13, 1.01] at 200k + 200k
for uniform 25k practice. It misses the screen even
before charging for the second order of training.

| Practice | Single 100k | First 50k then another 50k | Gain in points | Solver CPU | Oracle headroom |
|---|---:|---:|---|---:|---:|
| Random half | 74.11% | 73.31% | −0.80 [−2.02, 0.12] | −14.00% | 2.29 points |
| Uniform 25k | 74.80% | 73.83% | −0.97 [−2.20, 0.00] | −11.15% | 1.43 points |
| Information × yield | 75.37% | 74.05% | −1.32 [−2.66, −0.12] | −11.82% | 1.89 points |
| Information | 74.46% | 73.25% | −1.20 [−2.21, −0.31] | −14.75% | 1.78 points |

Oracle headroom is relative to the retry policy and
would require knowing which apparent solutions were wrong.
The paired intervals resample source groups with all
orders and alternatives together. Solver CPU is summed
over the recorded parts that would run, excluding both
training and the cost of switching models. Running the
same 50k again cannot help this deterministic solver.
Changing models gained 0.69 points over the identical
restart for the random half, and 0.40 for each other
method. None made up the loss relative to 100k.

**What failed.** With 50k + 50k, 9.16% to 9.85% of
requests actually reach the second learner. Early errors
that prevent a correct answer from the single 100k
search account for 0.34% to 1.15% of requests. Every
one used a terminal backward step. In 88.89% to 100%
of those cases the 100k solver finds a **lower-priced**
answer. This is conditional on an error. It does not
mean that picking a lower price always helps. Some
100k answers need a larger set of forward values. Try
[comparing completed joins](traced-pricing-answers.md)
on the same set of values first.

See `launch/{portfolio.py,poactions.py,pojoins.py,plot-retry-misses.py}`
and `po{1,2,3}.json`, using only the previously audited
`cs-tune.json` and `qs-tune.json` deployments.
