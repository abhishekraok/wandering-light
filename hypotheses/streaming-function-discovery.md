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
