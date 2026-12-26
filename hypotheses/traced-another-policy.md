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
