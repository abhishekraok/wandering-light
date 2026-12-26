# When should search trust its first complete program?

## Before comparing costs at completion, 2026-12-25 Pacific

The solver [learns procedures that run backwards](traced-learning-without-requests.md).
For a desired result and a known operand it computes
the missing operand and looks it up among earlier results.
To order these questions it uses the cost of the inverse,
the forward operation and the known operand. The price of
the missing operand is unknown. Once recovered, that
operand may require an expensive calculation. A cheap
question can lead to a very unlikely answer.

[Short searches sometimes return too early](traced-another-policy.md#retrying-only-after-a-miss-fails-on-tune-2026-12-25-pacific).
The [handwritten search](../experiments/traced_fragments/search.cpp)
already takes the minimum **complete** program price
among its feasible joins, then checks the winner.
Discovered inverses are fallible. Verify each candidate
by actually running the forward operation on all shown
pairs before trusting it. No extra example queries or
access to grades. The decision is how to rank verified
programs by what search learned. Check two questions.

* With the existing forward chart and same 10% reverse
  reserve, pay for more lookups **after** an answer fits.
  Choose the program with the smallest full forward price.
  Ties retain the earlier submission. Compare to the
  shortest action sequence with price breaking ties and
  to ranking the probes by known forward cost only.
  Spend up to 32, 256 or the remaining attempts, counting
  each check. Preserve the previous winner if the budget
  runs out. Keep failures and all checks in the bill.
  Test the disabled path and first-answer telemetry
  against the original, including pending computations.
* Use the ungraded learner with synthetic inverse
  procedures and separately the corrected student with
  learned inverses. Same lifted calls, delayed evaluation
  and caching, 10k and 50k on tune. Regrade independently.
  Expect a benefit for ungraded learning at small caps.
  Require at least a point overall and higher 4+ at one
  cap with at most half a point lost at the other. Check
  first and final answer differences. If genuine choices
  are too rare to allow this, stop the ranking trial.
  For a survivor include discovery, training, deployment
  and grading, give the cheaper solver 25%, 50%, 100% more
  attempts then double to cover CPU and elapsed. Replicate
  across orders and on excluded source groups. Require
  positive lower paired 95% bound and better 4+ at covered
  cost before dev.
* **Can the program itself tell us to continue looking?**
  Separately use the complete histories of
  [earlier tune searches](traced-choosing-questions.md)
  to compare how a 10k, 50k or 100k answer changes at a
  larger cap for the same learner. Separate misses,
  forward answers and completed joins. Forecast changes
  from the complete price, length and whether the answer
  required backward steps. Start with continuing only on
  misses, only on joins or on both, and with cuts at
  25%, 50% and 75% of the distribution of join prices or
  lengths in a workload. No feedback from the evaluator.
  Compare with keeping the cheaper answer on a change.
  Estimate CPU both from restarting and from reusing
  previous work, without claiming a speedup from replay.
  Require a gain of one point at no more than 10% extra
  estimated work, or at least 15% less work at equal or
  higher solve, relative to a measured uniform point.
  Any promising result must be run live against simple
  controls and refitted on training groups before further
  evaluation. Never fit on tune or dev. No locked test.

Evidence under `checkpoints/learning-value-20261221/` in
the main checkout.

## Price or length alone does not tell us when to continue

[The original replay](traced-another-policy.md#retrying-only-after-a-miss-fails-on-tune-2026-12-25-pacific)
lost to a single longer search. **At the shortest cap, most
recoveries come from earlier misses. At larger caps, correcting
an earlier answer matters about as much.** Replaying higher
limits with the very same trained policies gives the following.

| Change in allowance | Early solve | Later solve | Gain from misses | Wrong join becomes right | Right join becomes wrong |
|---|---:|---:|---:|---:|---:|
| 10k → 50k | 68.93% | 73.14% | 3.18% | 1.17% | 0.14% |
| 50k → 100k | 73.14% | 74.68% | 0.77% | 0.92% | 0.14% |
| 50k → 400k | 73.14% | 76.00% | 1.46% | 1.66% | 0.26% |

Changes are shares of all requests. No direct forward
answer changed grade. At 50k, 9.65% of requests ended in
a join. Their accuracy was 52.38%, rising to 60.23% at
100k and 66.79% at 400k. The price decreases in most
recovered cases but also in almost every loss. Keeping
the cheaper verified fit instead of the latest on each
change gives 74.66% at 100k and 75.95% at 400k.

Compare the registered rules with each measured uniform
cap between the endpoints. Pool the random, information
and weighted halves with the 25k uniform practice rule,
averaging across orders. The largest improvement within
10% extra solver CPU is +0.34 points when paying for a
restart and +0.60 under an optimistic estimate of reuse.
No rule saves 15% without a loss. The reuse estimate
takes the slower search on each continued task, ignoring
any extra work needed to ask about an early answer. No
live scheduler for this rule. Continue with comparisons
within the same reverse allowance.

See `launch/joinreplay.py` and `jc-bills.json` derived
from the same archived tune trials.
