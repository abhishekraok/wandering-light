# Does variety in the library improve reuse?

## Before selecting by typical use, 2026-12-27 Pacific

The [earlier selection experiment](traced-choosing-reusable-functions.md#extra-matching-costs-more-than-extra-search)
paid to find overlapping replacements in old solutions.
A cheaper measure of redundancy is already in the
[learner](../experiments/search_prices.py). For each
candidate we know what the problems in which it occurs
look like on average. Can we cover a greater variety of
needs at a given library size? This should matter most
when there is little room to store functions.

- Replay the archived 25k ungraded practice stream in
  each order. Keep its lessons, candidate memory and
  intermediate policies unchanged. Only reselect at
  export, then estimate prices in the usual way. Check
  exact agreement with the original learner. Keep the
  usual order by estimated savings inside each export.
- Try 24 and 96 functions. Take estimated savings as
  quality. Greedily maximize the determinant with
  diagonal equal to quality and off-diagonal equal
  to 0.9 times the cosine of usage vectors times
  the geometric mean of qualities. Center and scale
  candidate means across positive-savings candidates
  with the usual 0.25 scale floor. Use a zero vector
  as independent. This adapts [Chen, Zhang and Zhou's
  greedy selection](https://arxiv.org/abs/1709.05135)
  to skills that solve different problems.
- Compare to savings alone, shuffled usage vectors
  and a simpler alternative inspired by [Mouret and
  Clune's use of niches](https://arxiv.org/abs/1504.04909).
  Divide savings by one plus the number of functions
  already selected with the same outer operation.
  Include a prices-only reference. Report overlap,
  retained savings, solve, wrong and solve on reference
  length four or more. Use 100k and 10k deployment on
  training tune. Audit the answers separately.
- I expect real contexts to help most at 24 names.
  Pursue a method on source exclusions if at 100k it
  adds at least 0.5 points overall and one on 4+
  over savings at the same size, with overall change
  nonnegative at 10k. For the context method require
  improvement over shuffled contexts at 100k too.
  A gain over the smaller library alone tests
  capacity pressure. An efficiency claim needs to
  beat the ordinary 96 with all selection costs
  paid. No dev or test. Prefix `dvi`.
