# Should a solver count the different uses of each operation?

## Before separating the frequency and variety of calls

The cheapest complete programs dominate
practice. Calling a function in isolation
may say little about its use in a new
composition. An operation that has appeared
inside many different programs might
deserve more attention when extrapolating.
This borrows the idea of [continuation counts
in Kneser–Ney smoothing](https://web.stanford.edu/~jurafsky/slp3/old_sep21/ed3book_sep212021.pdf#page=55).
An [earlier count per solution](traced-recoding-solutions.md#one-vote-per-solution-does-not-improve-transfer)
still gave another vote each time the
same program was discovered.

* Keep [verified practice, learned functions
  and prediction of early exits](traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev)
  as in the public short job. On training
  tune reuse the model and 100k practice
  archive. Reproduce the compressed paths,
  prices and library. Keep all conditional
  weights and the stopping model fixed.
* At each operation remove the subtree it
  heads. Keep the rest of the program with
  a hole at that position. Replace every
  input read by the same symbol. In
  `sum(sort(x))`, the context of `sort`
  is `sum(_)` while the context of
  `sum` is just the hole. Count the
  distinct contexts for each operation.
  Compare the existing prior using every
  occurrence with the new counts. Add one
  to each count as before. Use halfway
  between them in log space as primary
  and full substitution as secondary.
* The two controls for each strength are
  shuffling context labels across all
  occurrences with the same argument
  signature before counting (seed 941302)
  and raising the ordinary prior to a
  power to match the entropy of the new
  prior. The latter isolates changing how
  concentrated the prices are. No new
  questions or feedback from grading.
* Test on training tune at 10k and 175k
  with indexed and affine subproblems,
  the learned early exit on the main
  problem and compiled loops everywhere
  in deployment. Check the reference
  against existing programs and regrade
  all submissions. Measure solves, errors,
  longer programs and actual work.
  Before interpreting a tie, check
  whether prices or answers changed.
* Predict at least half a point over the
  original at 175k with a positive change
  on four or more steps and no loss above
  half a point at 10k. Require a lead over
  both controls at 175k to credit variety
  of use, at most a point more wrong and
  no more than 5% extra attempted calls.
  If both qualify prefer half. Only then
  try an excluded-source comparison with
  fresh practice and both clocks paid.
  Training only. Prefix `d28tu` under
  `checkpoints/learning-value-20261221/`,
  2026-12-30 Pacific.

## Different surrounding programs do not improve the prior

![Solves and changes from the original prior](../reports/learning-value-20261221/counting-different-call-contexts.png)

**Keep counting calls.** At 175k, giving
half credit to context variety solved 76.98%
vs 77.32% with the original frequencies.
The change was −0.34 points [−1.90, 1.07].
Using variety alone gave the same score.
Both tied the original 69.03% at four or
more steps and increased errors from 17.87%
to 18.21%. They needed 1.54% and 2.69%
more attempts, respectively.

* Full substitution changed 75.41% of
  rounded prices and 8.25% of submissions.
  At 10k it tied the original 73.20%, while
  the halfway version gave 72.85%.
* The different uses counted for 45.96%
  of the original occurrences. Shuffling
  within argument signatures raised that to
  51.36%. At 175k those shuffled counts
  reached 78.01%, up 0.69 [−0.67, 2.08]
  over the original. Matching only the
  entropy gave 77.66%. No evidence here
  that actual program contexts help.
* Reconstructed the counts independently.
  Matched the original prices and functions,
  the reference programs and decisions at
  175k and a separate 10k run without the
  compiler. Regraded all submissions.
  Paired 95% intervals by generating source.
  Training tune only. No clock comparison or
  dev follow-up. Registered in `7c255859`,
  2026-12-30 Pacific.

See `checkpoints/learning-value-20261221/`
for `d28tu-frozen.json`, `d28tu-results.json`,
`d28tu.log`, `d28tuscore.log` and under
`launch/` see `d28tugrid.py` and
`d28tuscore.py`.
