# Can one small update per answer teach a general search policy?

## Before learning a correction per request

A small memory of recent solutions can be
[self-confirming](learning-from-errors-in-call-forecasts.md#short-memory-helps-on-repeats-and-loses-the-effect-after-shuffling).
[Translating advice](learning-to-use-a-foreign-policy.md#consistent-random-rankings-compete-with-learned-rankings)
makes credit assignment depend on decisions that
the learner itself made. Simplify to learning
directly from the surprise of each submitted
call. Use a real-valued key for the request,
avoiding a dictionary of probabilities entirely.

[Schlag, Irie and Schmidhuber](https://proceedings.mlr.press/v139/schlag21a.html)
used a delta rule to correct a stored mapping
in a fast weight memory. Here use a log loss
on action choices, with a fixed rate, no outer
network and no computation retained between
requests beyond moments, counts and a matrix.

* Use exactly the [same online streams](learning-from-search-with-random-features.md#before-removing-the-donor-entirely)
  on stack and Python. Each request has the
  same centered and standardized unit vector
  x of anonymous relations, with no projection.
  Zero history gives a zero vector. Start with
  W zero. Initialize action counts at one
  vocabulary's worth of evidence allocated by
  the starting price probabilities.
* Forecast by adding xW to the log counts
  and normalizing. Transfer the log change
  relative to the initial probabilities as
  before. After submitting, if a path contains
  priced calls, let y be their normalized
  histogram and p the distribution predicted
  before search. Add twice the outer product
  of x and y − p to W. Increment counts by
  the actual calls. Update the moments for
  every request. Do this within independent
  blocks and limits using only prior submissions.
* Compare to fixed, counts, omitting W from
  p in the update, only adding y, keeping
  the initial prior in the read and write
  instead of learning counts, and changing
  the rate to one or four. Also scramble
  feature coordinates independently at each
  request with seed 4491. Repeat prediction
  on the frozen solver's choices. Reconstruct
  every price from scratch, replay answers,
  and check fixed and count controls.
* At 10k and in Python expect at least half
  a point over counts, positive block-paired
  95% lower bounds over both counts and fixed,
  no loss in longer programs, at most 0.5 more
  points wrong and no growth in executions
  relative to fixed. Check 100k, early and
  late. Credit feedback only with a gain
  over using the current counts for p and
  over omitting the subtraction. Require
  positive lift in probability on independent
  calls over counts as a cross-check. Test
  the simpler rules on the same terms.
  This screen omits learning time. No tune,
  dev or locked test. Prefix `d28vt`,
  2026-12-30 Pacific.
