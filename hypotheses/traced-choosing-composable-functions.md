# When does a repeated computation become a reusable function?

## Before choosing functions by the variety of their uses

A learner may encounter one computation often because
many requests need the very same program. Another
computation shows up with different arguments and
inside different callers. The latter may be more
useful when the **next** program is unfamiliar.

This adapts two ideas, [counting contexts in a
language model](https://web.stanford.edu/~jurafsky/slp3/ed3bookfeb3_2024.pdf#page=60)
and [prospective compression](https://arxiv.org/abs/2605.09985).
We can check the mechanism before asking whether it
speeds up search. Can a library chosen on one set of
searches shorten programs found independently on new
questions? [Earlier work](traced-choosing-reusable-functions.md)
considered substituting behaviorally similar functions.
Here the only evidence for a function is the programs
that constructed it.

* Learn from the canonical untrained 100k searches
  among verified practice answers on each source
  complement. Use the original patterns with up to
  two typed arguments and positive net savings.
  Count a request once for a pattern. Use the first
  occurrence, visiting the root then its arguments
  in order. Record the supplying expressions after
  erasing input indices and the immediate caller with
  argument position, treating positions in commutative
  callers as one. Return to the user is a separate
  caller. No generating program, solution length or
  hidden example enters the learner.
* Let q be the fraction of pairs of distinct supporting
  requests with **both** a different argument tuple
  and a different caller. Add q times the gross
  savings to the original score, leaving search,
  code and arity limits unchanged. Use the original
  order for ties. Compare using only argument or
  caller diversity, reversing the preference using
  1 − q, and shuffling q within bands of support
  and definition size at seed zero. Include the
  original score. Test 96 functions first, then 32.
* Use the original tree compression algorithm with
  each frozen dictionary on the verified **untrained**
  programs on the excluded sources. Check expansion
  for every compressed solution. Count action tokens
  including input copies. Measure the reduction in
  tokens overall, at 4+, and on trees never seen in
  practice after erasing input indices. Pair changes
  in compression by generating program. Identify
  calls where both argument tuple and caller have
  appeared before but never in that combination.
  Report these opportunities without assigning them
  causal credit.
* Predict more compression of unfamiliar trees with
  two-sided selection. Try live search for a gain
  of at least 0.5 percentage points of the original
  unfamiliar tokens with no overall loss above 0.25
  points and a lead on unfamiliar trees over reverse
  and shuffle. Prefer both, caller, then argument,
  with larger libraries first. If no choice qualifies,
  diagnose how much compression remains possible from
  the same pool of definitions and where caller
  diversity arises. A compression gain alone would
  not establish a solve or compute gain. Keep tune,
  dev and locked test closed. Evidence in
  `checkpoints/learning-value-20261221/` with
  prefix `d28ef`. 2026-12-29 Pacific.

## Varied arguments predict reuse on unfamiliar programs

![How much a function library shortens independently found programs](../reports/learning-value-20261221/varied-arguments.png)

**Favoring different arguments improved compression
of unfamiliar programs from 9.11% to 10.21%.**
The extra 1.10 percentage points [0.57, 1.68] were
measured on verified solutions from an independent
search on excluded program sources. The proposed
joint score gained only 0.09 [−0.26, 0.45]. Requiring
different callers too discarded useful evidence.
The result depended on library size.

| Priority | All, 96 functions | 4+, 96 | Unfamiliar, 96 | Unfamiliar, 32 |
|---|---:|---:|---:|---:|
| Original | 11.75% | 11.54% | 9.11% | 5.76% |
| Different arguments | 12.72% | 11.83% | 10.21% | 5.67% |
| Different caller | 12.18% | 11.43% | 9.37% | 5.58% |
| Both | 11.77% | 11.37% | 9.20% | 5.76% |
| Reverse joint score | 11.48% | 11.31% | 8.94% | 5.24% |
| Shuffle joint score | 11.77% | 11.54% | 9.03% | 5.76% |
| All available definitions | 13.77% | 12.75% | 10.91% | — |

Unfamiliar trees account for 51.43% of solutions
and 59.57% of their tokens, including input copies.
In the larger library, 7.12% of learned calls on these
trees used a familiar argument tuple and familiar
caller in a previously unseen combination, versus
4.91% originally. That is a property of the selected
library. It need not have caused the improvement.

The only qualifying choice was the argument score
at 96. The shuffle and reversal were of the joint
score, so these controls need repeating for arguments
alone. Checked expanding every compressed solution
to its original tree. Intervals resample generating
programs. No new search decisions were made here.
See `d28ef-results.json`, `launch/d28eflib.py` and
`launch/d28efgrid.py`. 2026-12-29 Pacific.

## Before testing the argument score in live search

* Fit on the same verified training archives with
  96 functions. Hold each source partition out of
  compression and price fitting together. Compare
  the original score and the bonus for different
  arguments with reversing or shuffling the **argument**
  credit within the same bands used above for the
  shuffle. For reversal use one minus the fraction
  of distinct argument pairs instead of that fraction,
  retaining the same gross savings. Include the joint
  score to check the original prediction. Use PCG
  on the recompressed programs, preserving vocabulary,
  price clipping, regularization and feature choices
  from the solver with the original library.
* Use fresh deployments at 100k and 400k. Check the
  previous control, every expansion and independent
  grades. Compare overall, 4+, wrong, attempts and
  share of solutions using learned functions. Also
  separate the questions with unfamiliar trees in
  the earlier compression measurement from those
  never solved in initial practice. These are
  diagnostic groups. No selection by subgroup.
* I expect better compression to help the learner
  find new solutions. Require a gain of 0.25 points
  at either limit with a nonnegative average overall,
  at most half a point lost on 4+ and at most half
  a point added to wrong answers, or a 5% attempt
  saving with no solve loss and the same constraints.
  Prefer 100k. For credit to the rule require a
  mean lead over both reversal and shuffle at the
  qualifying cap. Check paired uncertainty by source.
  If it passes, measure whole jobs including learning,
  giving the cheaper solver extra attempts. Otherwise
  check where the additional compression came from.
  No dev or locked test. Prefix `d28el` under
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## Extra compression mainly helped where both policies succeeded

![Solves on excluded sources with the same libraries](../reports/learning-value-20261221/solves-with-varied-arguments.png)

**Keep the original library.** With a bonus for
different arguments, solved at 100k held at 75.74%
and attempts fell 1.47%. At 400k, solved fell
from 77.30% to 77.25% and attempts fell 0.54%.
Neither result passed. The paired differences in
points were 0.00 [−0.44, 0.44] and −0.05 [−0.49, 0.39].
Both comparisons resample whole sources.

| Bonus | Solved 100k | 4+ | Wrong | Solved 400k | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| None | 75.74% | 61.52% | 17.29% | 77.30% | 64.04% | 18.07% |
| Different arguments | 75.74% | 61.10% | 17.49% | 77.25% | 63.48% | 18.22% |
| Reverse | 75.94% | 61.94% | 17.19% | 77.35% | 64.33% | 17.97% |
| Shuffle | 75.79% | 61.66% | 17.49% | 77.20% | 64.04% | 18.22% |
| Different callers too | 75.50% | 61.10% | 17.44% | 77.20% | 63.62% | 18.17% |

At 100k learned functions appeared in 43.92% of
solutions with the bonus, up from 42.38%. Returned
programs changed on 11.50% of questions. Where
untrained practice missed, solved fell from 28.71%
to 28.55%. The two controls did at least as well
as the proposed rule at 100k.

On unfamiliar solution trees only 4.61% became
shorter. At 100k, 92.11% of the **net** extra
compression was on questions both policies solved.
Shorter reference programs accounted for 86.84%
of the net gain. These groups overlap. Even on
questions with shorter encodings, the old system
already solved 91.18% and the new one solved
97.06%. This descriptive breakdown uses the
independent practice solutions, so it cannot say
which functions would help where practice failed.

The original fit reproduced the saved weights and
both sets of control answers. Checked expansion,
source separation and grades. No timing claim.
See `d28el-frozen.json`, `d28el-results.json`,
`d28el-where.json`, `launch/d28elgrid.py` and
`launch/d28elwhy.py`. 2026-12-29 Pacific.
