# What should change when search has ruled out the easy answers?

## Before learning from the effort to reach each lesson

Suppose a question looks easy. A solver starts with
the likely short explanations and finds none that
works. What should it do differently now? Longer
search can use evidence from previous requests that
also took time to resolve. This draws on
[dynamic heuristic selection](https://arxiv.org/abs/2006.08246).
[Reweighting examples by learning progress](traced-learning-progress.md)
updated the guide for the entire search.
[Rewarding partial matches](traced-learning-from-partial-solutions.md#in-place-feedback-changes-few-answers)
examined candidate values during search. Try conditioning
an action estimate on the simple observation that
**the current search still needs an answer**.

* Use 100k verified practice and the 96-function
  [PCG fit](traced-fitting-search-prices.md) separately
  on each training complement. Reproduce predictions,
  counts and compressed labels, ignoring input copies.
  Observe whether the original untrained search on each
  practice request needed over 2,048 attempts for its
  verified program. Also test 512 and 8,192. Include
  inverse completions using the attempts actually paid.
  No information on a new request is available beyond
  its displayed examples and search so far.
* The primary statistic for an action is its log ratio
  of observed to expected occurrences on late solutions.
  Compute expectation by summing the original learned
  probabilities times each path's action count on these
  same questions. Add four to each sum before dividing.
  Add that statistic to each action's logit only for
  late searches. Freeze all shared weights. Include
  the same residual calculated over all examples and
  shuffling the late bit within compressed action count
  bands (one, two, three or more) at seed zero. Compare
  the marginal log ratio between late and all action
  distributions with the same smoothing, and simple
  temperature changes multiplying logits by 0.9 or 1.1.
* First score the verified programs from original 100k
  deployments on excluded sources. Measure relative
  negative log probability per action for solutions
  beyond each threshold. Report separately at 4+ and
  excluding backward completions. Check the effects
  on early answers as a diagnostic. No claims about
  finding solutions earlier from prediction alone.
  Pair 95% intervals by generating program. As a check,
  measure the same shifts on the untrained solutions
  rewritten in the learned vocabulary. They may use
  different algorithms. Do not train on either set.
* Test changing costs in a live search if either the
  primary or marginal statistic reduces action loss
  by at least 0.5% on late deployments and improves
  on their 4+ and forward-only subsets, beating the
  shuffle. Prefer 2,048 then 512 then 8,192. Give
  both simple temperatures a live control if it
  survives. If only the untrained solutions improve,
  identify what the new search changed before trying
  to adjust it. No new evaluation on dev or locked
  test. Records in `checkpoints/learning-value-20261221/`,
  prefix `d28tail`. 2026-12-29 Pacific.

## A later forecast helps only after the early guesses fail

![Log prediction loss after 8,192 attempts](../reports/learning-value-20261221/late-search-predictions.png)

**Only the residual at 8,192 attempts passed the
screen.** Here the residual measures which operations
were more common in late practice solutions than the
learner expected for those questions. On late solutions
of the deployed policy, using that signal reduced action
loss by 0.65% [0.36%, 0.92%]. On early ones it **increased**
loss by 0.77%. Moving every search to these prices from
the start would give up this distinction.

| Attempts before changing prices | Verified paths still to come | Change in late loss | At 4+ | Forward only | Shuffle on late paths |
|---|---:|---:|---:|---:|---:|
| 512 | 37.23% | −0.19% | −0.39% | −0.12% | −0.24% |
| 2,048 | 23.54% | −0.44% | −0.47% | −0.38% | −0.40% |
| 8,192 | 15.63% | −0.65% | −0.55% | −0.37% | −0.44% |

**The evidence specific to timing is weak.** At 8,192
the extra reduction over the shuffle was 0.21% of
baseline loss [−0.12%, 0.53%]. The shuffle preserved
the association with compressed program length. It
even did better on archived solutions from untrained
search, reducing loss 0.53% versus 0.49%. Restoring
the frequencies of late actions directly hurt by 0.60%
on the deployed solutions. Simply softening the
initial predictions helped by 0.13%.

All percentages of paths refer to verified solutions
with a priced action, excluding pure copies. Source
groups were excluded from fitting, then paired for
the intervals. The same questions can appear in
earlier experiments. See `d28tail-results.json`,
`launch/d28tailgrid.py` and `launch/d28tailfit.py`.
2026-12-29 Pacific.

## Before changing prices during a live search

Try the forecast that passed. The idea is to update
beliefs about which program is useful when a search
is still unanswered. Preserve the consequences of
earlier decisions, including newly invented code
and remembered values. Change prices only on new
operations. Stop judging by likelihood and count
the work to find a correct answer.

* On each source complement rebuild the late
  adjustment at 8,192 from the original one-pass
  fit. In forward enumeration change prices once
  before the next cost layer after reaching 8,192
  attempts. Keep the price of existing results. A
  newly cheaper operation catches up immediately.
  A dearer one skips operand combinations already
  tried. Keep constants and backward completion
  unchanged. Bound price reductions by the time at
  which the original schedule finishes computing
  each type of operand. Check enumeration against
  the expected unique time of each combination,
  then verify the disabled variant, identical prices
  and decisions before the change against stock.
* Deploy on excluded sources at 25k and 100k.
  Include shuffled timing labels, all examples,
  multiplying logits by 0.9 or 1.1 and applying
  the same learned residual from the start. No new
  fits from the scoring sources. Replay all answers.
  Report solved, 4+, wrong, attempts, common-solve
  effort, deployment CPU and elapsed. Show the share
  that actually reached the switch and how often a
  submitted program changed. Pair by source.
* Expect a small benefit, especially on long programs.
  Advance to a paid training and deployment test if
  the late rule at either cap gains 0.25 points with
  a paired lower bound above −0.25, with no mean loss
  at 4+ and at most 0.5 points more wrong, or saves
  5% of attempts with no mean solve loss and the
  same constraints. Prefer 25k. Require a better
  mean than the shuffle, the static adjustment and
  softening to attribute a gain to learning when to
  change. No cost claim until the adjustment is
  included in training and controls have extra work
  covering both clocks. Keep dev and test closed.
  Prefix `d28ec`. 2026-12-29 Pacific.

## Before pricing old solutions on the current problem

A second way of forecasting what is left uses
**the order of this particular search**. Suppose
an earlier program reads x and adds one. If similar
programs would already have been tried on today's
question, reduce their influence now. That same
program can remain plausible on a different problem
where addition costs more.

* Use the unchanged trajectories of the preceding
  experiment at 100k. Take the actual next cost layer
  after 8,192 forward proposals on each still open
  request. Ignore later information when forming
  predictions. Reconstruct every verified program
  on the practice complement in the deployed
  vocabulary. Sum the prices for the present
  request, including input reads. Keep programs
  that would cost at least as much as the next
  layer. Check the price calculation against
  actual forward solutions, and keep backward
  completions separate.
* For each action estimate how likely a program
  containing it is to remain. Count occurrences.
  Add eight pseudo-observations at the overall
  surviving fraction of actions. Add the log
  ratio to that fraction to the current logits.
  Use no change when no actions remain. Include
  half strength. This is a forecast using old
  expressions. They may use different arguments
  and need not be runnable here.
* Compare the previous late residual, softer
  probabilities, estimating the same ratio using
  the old program's own question, and a shuffle
  of old programs. Shuffle occurrences within
  compressed action count bands (one, two,
  at least three) preserving each program's input reads
  and number of other actions. This retains much
  of the mechanical preference for expensive
  actions caused by scoring only late answers.
  As another control use the new question's prices
  but average the survival fraction within each
  distinct operation price. This control pools
  evidence about which actions remain at that price.
* Report change in log loss on late forward solutions
  overall and at 4+, and on all late solutions,
  including backward steps. Also predict actions in
  independently collected solutions of the untrained
  search on the same late questions. Pair by excluded
  source. A price signal might look very good simply
  because we selected the answers by cost. Require
  a 0.5% forward loss reduction, no 4+ loss and a
  further 0.25% over both shuffle and price pooling
  to test it live. Prefer full then half. Treat a
  reversal on independent solutions as evidence for
  search-specific selection. No solve claim until
  live tests include the cost of prediction. No dev
  or locked test. Prefix `d28ei` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Better late predictions did not buy solves

![Changing operation prices during search](../reports/learning-value-20261221/live-late-prices.png)

**Keep prices fixed.** The residual that predicted
late operations better changed submissions on 0.68%
of requests at 25k and 1.12% at 100k. Overall it
lost 0.10 percentage points [−0.38, 0.19] at 25k
and tied at 100k [−0.25, 0.28]. It saved only 0.19%
and 0.65% of attempts. It passed neither screen.

| Limit | Price rule | Solved | 4+ | Wrong | Late | Δ attempts | Δ common | Δ CPU | Δ elapsed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 25k | Keep prices | 73.40% | 58.29% | 16.51% | 36.36% | 0.00% | 0.00% | 0.00% | 0.00% |
| 25k | Late residual | 73.31% | 58.01% | 16.51% | 35.97% | −0.19% | −0.70% | +0.98% | +1.25% |
| 25k | Shuffle timing | 73.40% | 58.15% | 16.61% | 36.36% | +0.03% | −0.15% | −1.34% | −0.86% |
| 25k | Every answer | 73.36% | 58.15% | 16.46% | 36.17% | −0.15% | −0.39% | +0.46% | +0.77% |
| 25k | Soften | 73.36% | 57.87% | 16.56% | 36.17% | +0.13% | +0.36% | +0.09% | +0.28% |
| 25k | Sharpen | 73.60% | 58.57% | 16.32% | 37.15% | −0.41% | −0.72% | −2.10% | −1.18% |
| 25k | Start with late prices | 73.26% | 57.02% | 16.61% | 35.77% | −0.71% | −1.53% | −0.33% | +0.56% |
| 100k | Keep prices | 75.74% | 61.52% | 17.29% | 45.85% | 0.00% | 0.00% | 0.00% | 0.00% |
| 100k | Late residual | 75.74% | 61.52% | 17.34% | 45.85% | −0.65% | −1.33% | +0.31% | +1.11% |
| 100k | Shuffle timing | 75.69% | 61.24% | 17.39% | 45.65% | −0.71% | −1.71% | −1.87% | −1.23% |
| 100k | Every answer | 75.69% | 61.52% | 17.39% | 45.65% | −0.37% | −0.37% | −0.11% | +0.28% |
| 100k | Soften | 75.60% | 61.24% | 17.39% | 45.26% | +0.60% | +1.48% | +2.35% | +2.64% |
| 100k | Sharpen | 75.79% | 61.52% | 17.34% | 46.05% | −0.88% | −1.59% | −1.75% | −1.20% |
| 100k | Start with late prices | 75.45% | 60.53% | 17.49% | 44.66% | −0.96% | −2.33% | +0.80% | +1.27% |

* The switch reached 24.65% of requests at both
  limits. Late is the solve rate on that subset.
  Common compares attempts on requests solved by
  both the indicated rule and the original search.
  Full deployment times include grading, exclude
  training, and have only one timing per excluded
  partition. Small differences may be noise.
* At 4+ the changes were −0.28 points [−0.98, 0.41]
  and 0.00 [−0.70, 0.70]. Starting with the late
  rule changed over 5% of submissions, losing
  ground at both caps. Sharpening helped a little
  on both. This comparison does not establish
  a gain from sharpening.
* Disabled and identical prices reproduced all
  original decisions. Checked the time at which
  each combination becomes available across the
  tested price range. No disagreement before the
  switch. Rebuilt the corrections from practice
  with the scoring sources excluded. Replayed
  every submission and recovered the archived
  control at 100k. Intervals group by source.

See `d28ec-frozen.json`, `d28ec-results.json`,
`launch/d28ecgrid.py`, `launch/d28ecfit.py`,
`launch/d28ecdriver.py`, `launch/d28ecadapt.hpp`,
`launch/d28eclive.py` and `launch/d28eccell.sh`.
2026-12-29 Pacific.

## Repricing old programs helps predict a different search

![Predictions conditional on which programs could still fit the budget](../reports/learning-value-20261221/surviving-programs.png)

**The gain depends on who solved the problem.**
At the switch, 39.06% of old programs on average
remained expensive enough to be eligible on questions
later solved by forward search. Reweighting by these
survivors raised forward action loss by 0.26%
[−0.40%, 0.91%]. The 4+ change was +0.70%.
Stop before a live trial. Half strength missed the
criterion too.

| Change in loss | Current forward | Forward 4+ | All current | Untrained solver |
|---|---:|---:|---:|---:|
| Reprice on the current problem | +0.26% | +0.70% | −0.48% | −2.47% |
| Pool by price | +0.02% | −0.24% | −0.11% | −1.65% |
| Shuffle the old programs | +0.22% | +0.34% | −0.24% | −1.67% |
| Keep each old program's own prices | +3.64% | +4.32% | +2.15% | +0.18% |
| Reprice at half strength | −0.13% | +0.07% | −0.50% | −1.48% |
| Soften | −0.32% | −0.51% | −0.14% | −1.10% |
| Previous late residual | −0.30% | −0.23% | −0.63% | −0.74% |

The reduction on the untrained solver's programs was
2.47% [1.96%, 2.97%]. It beat pooling by 0.82%
[0.36%, 1.29%] of initial loss and shuffling by
0.80% [0.52%, 1.07%]. Both solvers were evaluated
on requests still open at the same switch in the
deployed solver. Their **successful** subsets can
differ, as can their solutions. These improvements
are forecasts of verified paths, with no credit
for solves.

Included backward completions in the last two
columns. Verified the cost of each forward solution
and the disjoint training vocabulary induction.
Intervals group requests by generating program.
See `launch/d28eifit.py`, `launch/d28eigrid.py`
and `d28ei-results.json`. 2026-12-29 Pacific.

## Before explaining the difference between solvers

Does the forecast favor the solutions of an untrained
solver on exactly the same questions? Or does it help
on questions that the trained solver never managed
to answer?

* Reassemble the last study by request. Partition late
  successes by common solves and either solver alone.
  On common solves check which have the same action
  counts after compressing both solutions in the
  deployed dictionary. For the remainder compare the
  effect of repricing using the same request weights
  on the two answers. Hold out generating sources
  exactly as before. Group intervals by source.
* For earlier solutions missing from the trained solver,
  separate wrong submissions from unanswered requests,
  and forward from backward discoveries. Measure the
  potential extra solves as a share of **all** deployment
  requests. Count only late forward solutions of the
  other solver, with at least one predicted action.
  Report what share of their programs the deployed
  prices put below the switch. For any which look
  cheaper, inspect whether their expression changed
  or some action cannot be reached.
* I expect different solutions on common requests to
  explain most of the advantage. Reconsider live search
  for the unanswered requests only if their attainable
  gain exceeds 0.5 percentage points and the forecast
  reduces loss there by at least 1% and beats both
  shuffle and pooling. Use this diagnostic to locate
  the effect. A solver cannot tell which answers the
  teacher would have accepted. Prefix `d28ej` in the
  same directory. 2026-12-29 Pacific.

## The forecast mostly helps on questions already solved

![Where the lower loss comes from](../reports/learning-value-20261221/forecast-by-solver.png)

**Leave the live rule unchanged.** Of the 2.47% loss
reduction on solutions of the untrained search, 1.85%
of total loss came from questions the deployed search
also solved. Different action counts on those questions
contributed 1.37%. On such disagreements, giving each
question equal weight, the loss fell by 2.49% for
untrained paths and 0.07% for deployed ones. The
difference in reductions was 2.42 percentage points
[1.52, 3.35], paired by source.

| Only untrained search solved | Share of all requests | Change in action loss |
|---|---:|---:|
| Deployed search submitted a mistake | 1.02% | −3.30% |
| Deployed search returned nothing | 0.34% | −3.87% |
| Returned nothing and untrained solution was forward | 0.19% | −3.33% |

The last row is too small to motivate a live trial.
Even returning every such answer would miss the
0.5-point target. The 2.47% comparison weights by
total action loss. It includes backwards completions
and uses the same definition of late as above.
On common successes 46.84% had identical action
counts. No archived solution was priced below
the switch layer after compression. Reconstructed
all scored losses from the original programs,
decisions and prices. See `d28ej-results.json` and
`launch/d28ejgrid.py`. 2026-12-29 Pacific.
