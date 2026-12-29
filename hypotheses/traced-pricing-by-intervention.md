# Which learned functions earn an early place in search?

## Before pairing randomized prices on practice

A shortcut can [save work when it appears and cost work on other requests](traced-need-for-an-invention.md#calls-save-search-where-they-appear-and-cost-search-elsewhere).
[Ranking by predicted use](traced-conditional-library.md#a-small-active-set-works-better-with-the-question-but-saves-little-time)
did little against the full library. [Ranking by work saved](traced-need-for-an-invention.md#earlier-work-predicts-gains-even-when-it-predicts-little-about-use)
separated requests but choosing between two entire policies did not pay.
Try to learn which *individual operations* should wait, without
ever removing them. The distinction between the outcome and the
effect of changing a decision motivates this experiment. See
[Nie and Wager](https://arxiv.org/abs/1712.04912) for centered
treatment estimation. Here we can intervene directly and pair
outcomes on an identical request.

* For each source fold of traced mining, take the [verified one-pass library](traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost)
  trained on its complement. Use `tlv0` models and the corresponding
  exclusions from `folds.json`. These comparisons become training
  data. Use only training tune for the first downstream screen.
  Never use dev or test for fitting, selection or this pilot.
* For each held-out practice request, choose independently which
  invented operations to delay by six price units, with probability
  50%. Repeat on exactly the complement, keeping all other prices
  fixed. Use two independent pairs (seed 28120 and 28121), plus the
  original prices. Freeze 25k attempts, lift, joins at 10%, lazy
  scheduling, caching, delayed consumption by type and incremental
  join indexing. Preserve the regular grader and independently audit.
  Use separate processes and charge both clocks per cell.
* Record assignments, original prices and visible descriptors before
  search. Keep unsuccessful searches and assignments that never occur
  in a solution. For each pair form the difference in summed features
  of delayed actions. Include price, gain over the original expansion,
  syntax, types, prior use, fit to the request and the other available
  operations. Learn one linear effect per feature, shared across
  functions. Constant shift, solve, wrong, log CPU and execution effects
  are estimable separately. The primary target rewards solves minus
  0.1 times mistakes minus 0.04 per doubling of CPU with a 0.2 ms
  floor. Use ridge with one tenth of the average diagonal of the
  Gram matrix as penalty. No identities of requests or generators
  in the predictor. Check cross-pair and held-out-fold predictions.
* Expect more variation in cost than solves. Report how often
  changing prices changes the submitted program, grade, and work,
  relative to the original and within pairs. Continue to a tune
  screen if at least 1% of outcomes change between assignments
  or the typical pair changes executions by at least 5%. Give
  uniform, frequency and random prices the same controls. The
  diagnosis does not establish that extra practice pays. Require a
  paid comparison before recommending a solver. Evidence directory
  `checkpoints/learning-value-20261221/` in the main checkout.
  Prefix `d28a`. 2026-12-28 Pacific.
