# Can a solver repair its own action forecasts while serving requests?

## Before adjusting forecasts with live calls

[Counting earlier answers](learning-names-from-its-own-solutions.md#native-frequencies-improve-python-search-without-buying-more-tests)
helps an anonymous policy. Return to the ordinary
named stack solver. Its offline fit should already
anticipate many common operations. An unexpected
use is stronger evidence for change than a use the
forecaster saw coming. Unlike [conditioning on
the current search surviving](traced-pricing-remaining-work.md),
correct the distribution for future requests. No
new tests, graded examples or intermediate fits.

* Start with the ordinary verified 100k practice
  policy including the learned library, early exits,
  compiler, extra questions and affine proposal.
  Use each excluded training source once, with
  the same source-grouped blocks as the
  [online translation experiment](learning-names-from-its-own-solutions.md#before-learning-from-ungraded-stack-solutions).
  Keep limits of 10k and 175k independent. No
  grading or new requests visible during updates.
* After each submitted answer count the priced
  calls in its path, including repetitions. Omit
  input reads and actions without a model entry.
  For a path with n counted calls add n times the
  original forecast for its request to the expected
  counts. For earlier observed counts C and expected
  counts E, multiply the ordinary forecast for
  each operation by (1 + C) / (1 + E), then
  renormalize before rounding. Apply the same
  adjustment to any subquery. Reset all counts at
  the block boundary. Keep no old programs.
* Compare to ordinary prices and to using n
  times the request-independent training prior
  for E. Include mixing half the log correction
  into the original forecast. Also start with
  equal odds on the original and corrected
  policies, updating the odds after each answer
  by the ratio of probabilities assigned to
  its calls before the answer, treating them as
  independent for this update. Use these odds to
  average probabilities on the next request.
  This measures which policy predicts the path
  the learner itself found. It does not measure
  how likely the answer is to be correct.
* Expect the full correction to gain 0.5 points
  at 175k with a positive stream-paired 95%
  lower bound, no loss at 4+, at most 0.5 points
  more wrong and at most 2% more executions.
  Check 10k and the first and second halves.
  Require the same of alternatives to advance
  to whole-job timing. Credit the conditioning
  or weighting only if the paired lower bound
  is positive against its removal. Check every
  update, price, submission and baseline against
  frozen evidence. No dev or locked test.
  Prefix `d28vm`, 2026-12-30 Pacific.
