# Can the solver learn which paths repeat work?

## Before the pilot, 2026-12-21 Pacific

[Cycles](learning-to-undo-search.md) taught the typed solver to
work backward. More often a new result equals *some other*
value already encountered by search. Can this teach useful
knowledge of which computations can be skipped? This is related
to Taylor and Korf's [learning to prune duplicate paths](https://aaai.org/Papers/AAAI/1993/AAAI93-113.pdf).
These are empirical generalizations. There is no completeness
guarantee. Harmless steps can appear redundant because other
steps are cheap on the training distribution.

Unlike the [per-question reward for new values](traced-operator-credit.md)
or the [filter for expensive compositions](traced-expression-grammar.md),
look for redundant **pairs** on past requests. Measure the chance
that a call yields a new state after a particular preceding call.
Give the first incoming path credit for a new state. Failed
executions get no credit. Learn from failed searches too, with
no use of reference answers, hidden grades or domain rules.

* Start on the typed [discovery stream](search-learning-across-machines.md)
  at 1024 calls as in the reversal experiment. Collect pair
  counts in the first 12.5% of the stream, then freeze a filter.
  Start with no observed discoveries after at least 8, 32, or
  128 trials. Try 1%, 5% and 20% cutoffs after 32 trials.
  Keep the action prices, online fitting schedule and type
  bound. Never prune root calls. Charge checks and learning in
  real time. Allow skipping to free execution budget. Include
  a control still charging the skips to test overgeneralization
  and a random filter matched by action types or by proposal
  mass. Check a second control using only the operation attempted,
  ignoring its predecessor. Try pruning only pairs that
  consistently produce a duplicate without raising too.
* Compare with forward search and if useful check compatibility
  with learned reverse search, keeping verified joins exempt.
  Require a point of solve improvement including positive change
  on longer questions at no added cost, or at least 10% lower
  CPU and elapsed at the same or higher solve rate. Advance
  from the initial order to a rotating comparison across seeds
  0, 1, 2 and the changed-goal stream only if the screen passes.
  Prefer the most conservative within half a point. Give cheaper
  competitors 10%, 25%, 50%, then 100% extra calls as needed
  to cover cost. Require a positive paired 95% interval over
  roots and a positive 4+ change at covered cost against the
  strongest unlearned control to claim improved solving.
* If useful, try the same idea on traced. An incomplete delayed
  column tells us nothing about whether it would have discovered
  a new value. Count only fully adjudicated proposals. A
  separate registration will specify pairing, controls and
  deployment budgets. No tuning on dev, no locked test.

Keep new code for pilots, costs, data digests and records in
`checkpoints/learning-value-20261221/` in the main checkout.

## Do the saved calls pay for the decision?

On the initial discovery order, allocating freed calls
to deeper search improves solve rate. Replaying the same
limit while charging skipped calls gives almost no change.
The initial timings also show that fewer calls can cost
more. Timing changed during this block, especially on the
later controls. The first period and the full unmodified
solver reproduce the original paths and costs in calls.
All returned paths replayed successfully.

| Filter | Solve | 4+ steps | Change in CPU | Change in elapsed |
|---|---:|---:|---:|---:|
| Original | 45.05% | 14.19% | — | — |
| Observe only | 45.05% | 14.19% | +2.83% | +3.35% |
| No discoveries, minimum 8 | 46.91% | 16.62% | +7.42% | +6.98% |
| No discoveries, minimum 32 | 46.97% | 16.62% | +6.98% | +5.86% |
| No discoveries, minimum 128 | 46.76% | 16.29% | +6.06% | +5.23% |
| At most 1% | 46.86% | 16.62% | +8.81% | +7.56% |
| At most 5% | 47.07% | 16.79% | +9.28% | +7.95% |
| At most 20% | 46.65% | 16.54% | +9.00% | +7.75% |
| Always successful duplicate | 46.91% | 16.54% | +16.62% | +15.93% |
| Charge skipped calls, minimum 32 | 45.11% | 14.27% | +23.72% | +22.77% |
| Random matched by type, minimum 32 | 41.65% | 13.27% | +46.24% | +44.61% |
| Ignore predecessor, minimum 32 | 45.27% | 14.53% | +32.49% | +31.73% |

At the 5% cutoff, charging skips gives 44.89%, random
41.12% and ignoring the predecessor 45.21%. The last
control at 20% gets 41.44%. Check the smallest change
to the algorithm within half a point of the best, no
discoveries after at least 128 trials. Run fresh controls
at equal, 10% and 25% larger budgets on the same order
before deciding whether this passes the screen. See
`launch/{duplicate.py,duplicate-run.py,duplicate-pilot.sh,dp-check.py}`
and `dp1-proof.json`.

## Comparing at covered cost

![Pruning against more forward work](../reports/learning-value-20261221/prune.png)

Spending the saved calls deeper in the search did help
at a fixed number of calls. The conservative filter adds
1.70 points [1.12, 2.34] at equal cap, but needs 8.13% more
CPU and 8.76% more elapsed on repeat. Giving forward search
10% more calls covers both. The gain is then **+0.85 points
[0.32, 1.38]** overall and +1.18 [0.42, 2.02] at 4+. At
25% more forward calls the estimated gain is +0.11 points
[−0.32, 0.53] and savings are 11.03% CPU, 9.16% elapsed.
This misses both criteria. Stop on this initial order.
Paths and calls reproduced exactly, independent replay
checked all answers and timing varied considerably between
blocks. See `launch/{typed-cover.sh,plot-prune.py}`,
`dc1-proof.json` and `dc-paid.json`.
