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
