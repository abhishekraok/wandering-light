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
