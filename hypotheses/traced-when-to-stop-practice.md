# When has a search taught enough to stop practising?

## Before measuring what late discoveries teach

**The useful event in practice might be learning an operation
that shortens other solutions.** Counting new answers treats
all of them alike. Expensive tasks may supply the only evidence
for a new procedure. Or the learner may already know how to
express most of what future practice will find.

[Library learning](https://arxiv.org/abs/2006.08381) and
[compressing program collections](https://arxiv.org/abs/2211.16605)
suggest a simple transfer test. Measure how cheaply we can
describe programs discovered **elsewhere**, using the new
procedures and the frequencies learned with them.
[Optimizing compression on the training solutions](traced-choosing-reusable-functions.md)
and [trying to keep the submission rate in a target range](traced-practice-horizon.md#the-savings-were-real-but-the-shorter-practice-lost)
have not sufficed to improve search. The question here is how
much expensive practice a learner can do without.

* Use the [same 100k practice trajectories](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources)
  and source folds. Take a snapshot of verified solutions
  whose recorded search work is at most 1k, 5k, 10k, 25k, 50k
  or 100k attempts. Per request clip the recorded work at that
  threshold to estimate a work fraction. This is a proxy.
  A shorter actual attempt cap also moves the switch to backward
  search, so it can yield different programs.
* From each snapshot induce the standard library with up
  to 96 definitions. Apply the same shortest-token rewrite to
  the held-out sources' verified **practice** programs written
  in the base language. Check parity for training rewrites
  and invert every held-out rewrite before counting it. Measure
  fractional savings in actions including reads, relative to
  the raw programs. Independently estimate a code length from
  unigram frequencies with add-one smoothing. Include end and
  copy symbols, with a uniform index for each copy. Report
  savings relative to a uniform distribution over the original
  alphabet. Show frequency learning alone without rewriting.
  Condition on the learned library being available to both
  sides. These measures test generalization of the code. They
  omit learning cost and are proxies for search utility.
* Compare to the same volume of verified programs sampled
  uniformly in each training complement, keeping file order.
  Average over seeds 0 through 4. Also measure the share of
  function calls in correct [150k deployments](traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources)
  whose definitions remain available. Count occurrences, verify
  the full library against the archived fits and keep folds
  separate until aggregating. Deployment is used only for this
  retrospective check on excluded training sources.
* Expect the first 25k to retain over 90% of the full coding
  benefit while using at most 60% of the attempts. I expect
  **more** of the savings from frequency learning to survive
  than of the savings in action count. Test the 25k cap live
  if it meets those work and coding thresholds and retains at
  least 80% of the full reduction in actions and 85% of calls.
  Otherwise test 50k if it meets the same retention criteria
  with at most 80% work. No solve claim until then. If neither
  qualifies, examine the source of irrecoverable losses before
  changing practice. No tune, dev or test. Prefix `d28q` under
  `checkpoints/learning-value-20261221/`. 2026-12-28 Pacific.
