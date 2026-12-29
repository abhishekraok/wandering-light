# Which examples should a learner see during practice?

## Before predicting which example exposes a mistake

[Representative example selection](https://proceedings.mlr.press/v80/pu18b.html)
uses a predictive model to add informative constraints.
Here a teacher with labeled training examples wants to
transmit the important distinctions cheaply. Can failed
searches teach it what makes an example informative?

[Requesting a new label](traced-asking-for-feedback.md)
asked about an extra check at a particular point in a
search. [Refining the problem during search](traced-refining-examples.md)
had to verify a candidate on the rest of the request.
Here selection is **only for offline training**. The
solver can search on a few training pairs, verify each
answer against the entire training specification, discard
mistakes and still learn from what it found. Deployment
always uses its original request.

* First screen the historical 100k practice misses on the
  mining split. Use wrong programs that passed the shown
  examples. Assess selection on the **other training pairs**
  alone, since by construction the program passes the initial
  ones. Verify the labels by replay. Hide the program, the
  pair index and the generator from every chooser. Compare
  selectors on a common pool including only requests with
  enough pairs. Record coverage, rejection of the historical
  mistake and serialized size relative to the full shown
  question. This measures diagnosis after a proposal.
  A different subset can change the proposal itself.
* Use the existing grouping by source. Train a linear
  predictor on the other source folds, using within-request
  differences in the response of the old programs to each
  pair. Use generic features of the input, output and their
  shared tokens, lengths, repetition and rarity across the
  request. Compare the top ranked examples with a preference
  for distinct outputs, with and without a penalty for
  length. Use uniform selection without replacement, shortest
  pairs, distinct outputs preferring short examples and
  rare outputs as controls. Report grouped uncertainty.
* Examine two or three selected examples. Predict the
  learned choice with distinct outputs helps against random.
  For live search require at least 90% of these mistakes
  exposed on at most 65% of the original bytes. Prefer the
  qualifying rule using the fewest bytes. Within 2 points of
  that size prefer fewer fitted parameters, then the better
  rejection rate. Only learn a ranking if it gains at least
  3 points over the best equally cheap simple alternative
  with a positive paired lower 95% bound. Otherwise carry
  through the simple alternative if it qualifies. Use a
  fresh training-only screen for the effect on actual
  search, charging all learning and selection. No tune,
  dev or test. Evidence in `checkpoints/learning-value-20261221/`
  with prefix `d28w`. 2026-12-28 Pacific.

## The ranker chooses longer examples for a small gain

![Which examples expose old errors](../reports/learning-value-20261221/teaching-constraints.png)

**Skip live search for these selectors.** The best ranker
caught 87.27% using 79.26% of the bytes of the original
request. Random selection caught 85.40% using 61.83%.
No choice reached 90% even without the size limit.

| Rule | Pair budget | Mistakes caught | Bytes used | Change from random in points |
|---|---:|---:|---:|---:|
| Random | 2 | 77.89% | 41.22% | Reference |
| Rank, prefer different outputs | 2 | 81.43% | 53.37% | +3.54 [0.04, 6.87] |
| Also penalize length | 2 | 80.64% | 51.02% | +2.74 [−0.93, 6.29] |
| Random | 3 | 85.40% | 61.83% | Reference |
| Rank, prefer different outputs | 3 | 87.27% | 79.26% | +1.87 [−1.07, 4.69] |
| Also penalize length | 3 | 85.15% | 75.60% | −0.25 [−3.46, 2.80] |

The lower budget gives some evidence for ranking over
random at the same number of pairs. Both ranked choices
used more bytes. A learner trying to shorten questions
should keep the random control. This was a test of
diagnosing a known mistake, with no deployment or timing
claim. An alternative search could find a new mistake.

The archive was the audited `d28m0-selective` practice.
The screen covered 100.00% of its wrong submissions at
both limits. Within each training request, center the
token features and indicators of failure on each unused
pair. Fit ridge regression across the other source groups.
Score new pairs by the fitted coefficients, optionally
subtracting 0.15 times log byte length. Prefer distinct
outputs by taking their highest-ranked examples first.
Random rates are exact expectations. Intervals are 95%
paired by program source.

Use `d28wfix-results.json` and `launch/d28wfix.py`.
The initial `d28w-results.json` labeled the paired
contrasts in reverse. Recomputed them, checked the
sign against every rate difference and verified all
original rates were unchanged. 2026-12-28 Pacific.
