# Learning new functions after discarding old answers

## Before the experiment, 2026-12-21 Pacific

The [small learner](traced-stream-statistics.md) keeps fixed
statistics for a fixed action set. The [function learner](traced-open-search.md)
goes back over earlier solutions when new functions arrive.
Can a solver keep inventing operations with bounded memory,
without needing to go back to earlier tasks, answers or grades?
This is complementary to [transferring to new actions by
executing them](action-effect-ranking.md).

Use the existing [typed subtree generator](../experiments/traced_fragments/library.py)
on the current answer only. For each reusable pattern of up
to eight tokens, including its holes, update a counter at most
once per problem. Use a bounded table following
[Misra and Gries](https://people.csail.mit.edu/moitra/docs/6854notes4.pdf#page=6).
When full, an unseen item decrements all counters and evicts
those that reach zero. Each surviving entry remembers the
number of matches and sum of question vectors since insertion.
The eviction counter is separate. No old answer or question
is needed to promote a pattern to an action.

Select by estimated compression savings as in the original
learner. Score a new action from its support and feature sum
using the same centered ridge projection as the old ones.
Keep the covariance of the original observations. New events
can overlap one another, so compare giving them full or half
weight, using frequency alone and just assigning a default
price. Start with a candidate table four times the library
limit of 96. Also check a table of the same size as the limit
and one sixteen times as large. Report actual numerical memory,
with template storage separate. The number and description
length of patterns are bounded. The benchmark still stores
requests for evaluation.

First, rebuild the halfway snapshot of the anonymous ungraded
order 0 ridge stream. Replay its own submissions in order once,
filtering out all grades. Require identical base statistics
and reproduce the original predictor when the table is disabled.
Compare the same history without functions and a full archive
refit with functions on the same paths. Use 10k and 50k on
tune with 10% joins and delayed execution. Check the standard
features as well. No dev or locked-test selection.

I expect at least +1 point or 10% less solver CPU and wall
at no accuracy loss on one budget with no loss over a point
on the other. Prefer the smaller table and full weight if
close. Check eligible designs with a 20 ms screen and
excluded training groups at 50k. Require a paired 95%
interval above zero by source and positive change on 4+ to
claim an accuracy gain. Check first encounters across orders
including the cost of the bounded update if promising. Pay
for larger controls as needed in 25%, 50%, 100% increments
to cover both CPU and elapsed. The primary interest is a
portable way to grow a vocabulary without an answer archive.
Evidence in `checkpoints/traced-open-20261220/` in the main
checkout.

## Predicting new actions from one pass of first answers

**On tuning groups the standard representation works
even when the candidate table fills.** The larger table
helps both encoders, but never fills on this training prefix.
Those runs test the projection and the lack of replay.
They give no evidence about eviction. Disabling candidates
reproduced the corresponding frozen predictor exactly.
The sufficient statistics for original actions were
identical with and without the new candidates.

| Candidate table relative to library limit | Relations, 10k | Relations, 50k | Standard, 10k | Standard, 50k |
|---|---:|---:|---:|---:|
| No functions | 64.95% | 68.73% | 65.29% | 68.04% |
| Same size | 64.60% | 68.04% | 65.29% | 68.04% |
| 4× | 64.60% | 68.04% | 67.70% | 69.42% |
| 4×, half mass | 63.57% | 66.67% | 65.98% | 68.38% |
| 4×, count-based price | 63.57% | 67.01% | 65.98% | 68.38% |
| 4×, constant price | 63.57% | 67.01% | 65.29% | 67.70% |
| 16× | **65.98%** | **70.10%** | 67.01% | **69.76%** |
| Refit with full history | 66.67% | 71.13% | 66.67% | 69.76% |

At 50k the relations learner with the largest table moves
4+ from 55.75% to 59.29% and uses 9.58 CPU seconds vs 10.82
with no new actions. Standard with 4× moves 53.98% to
54.87% in 10.39 CPU seconds vs 10.49. Each refit uses
the same first answers as its corresponding alternatives.

At 4×, evictions leave 51.04% of the final library slots
filled for relations, 54.17% for standard. Learning state
at peak table occupancy uses 0.694 MiB and 1.202 MiB
respectively (feature arrays and 64-bit counter equivalents).
The final pattern keys use another 15.10 KiB and 14.29 KiB
as JSON. At 16× peak occupancy is 91.41% and 89.00%,
requiring 1.690 and 2.710 MiB plus 64.48 and 62.89 KiB of
keys at the end. This excludes object overhead, the current
task and the compiled policy. All grades agreed on replay.
See `launch/{bounded-invention.sh,bounded.py,bounded-fit.py}`,
`bk{r,s}-checks.json`, `bk{r,s}-*.npz`, the associated rows
and `audit-bk.json`. Continue with 16× for relations, 4×
and 16× for standard.

## When should a function become available?

The learner need not keep its original answers, even after
it changes the action set. Each new function has a definition
in the original language. Expand the calls in **just the current
submission** and immediately update the same statistics.
The next update can change or remove functions. A learned
function ID is local to the batch where it can be used.
This also avoids stale keys when a definition changes.

Use the eligible designs on first encounters from equal
prices and ungraded answers. Use the
[doubling schedule](traced-stream-statistics.md#can-the-learner-run-without-knowing-the-length-of-the-stream)
if the simpler schedule passes its retention test, otherwise
the original fractional schedule. Compare induction at
every update to waiting until halfway on the fractional
schedule. On doubling, compare to waiting for support by
requiring past question groups to reach the candidate
table size. No future length enters that rule. Compare
to the same schedule learning prices only. Check expansions
by replaying the resulting expression on the shown examples.
Compare prices and programs to their frozen copies on the
first common batches. Include the time to expand and fit.
No grades feed back into the solver.

Predict that earlier access improves the second half over
the delayed version. For a first-order screen require at
least half a point overall or 10% less CPU with at most
half a point loss. For the simpler representation also check
against the standard control. If promising repeat shuffles
and require a positive paired interval on the full stream
and positive 4+ change over the price learner at covered
cost. Include a comparison to the strong given table and its
larger search budgets. If the second-half gain fails,
report it. The primary interest is a live learner without
an answer archive.
