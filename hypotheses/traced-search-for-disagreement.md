# Can a learner ask for a different computation without new labels?

## Before challenging the first apparent solution

A program that passes the shown examples
supplies its own **negative goal**. On a
made-up input, ask for another program that
passes the same examples and disagrees with
that answer. There is no claim the first
answer is wrong. This is a method of finding
a second explanation. It adapts the idea of
[distinguishing inputs](https://people.eecs.berkeley.edu/~sseshia/pubdir/icse10-TR.pdf).
The [verification experiment](traced-asking-for-feedback.md#searching-with-the-failed-check-repairs-more-programs)
used a known failure and unlabelled checking
inputs. Here neither is available.

* Use the excluded training sources and the
  same policy learned from 20k practice as in
  [the forward price comparison](traced-rounding-search-prices.md).
  Reproduce first answers and ordinary menus
  at 10k and 50k. For any first program,
  including one that will eventually fail
  a test, generate probes from the shown
  inputs only using the [earlier changes to
  arguments and items](traced-behavioural-evidence.md).
  Try up to 32 edits to find up to four new
  inputs where the initial program returns
  one value. Keep the original question's
  prices. No hidden inputs, grades, source
  identifiers or descriptions for the decision.
* Use the first usable probe alone, then
  all available probes. For the latter, require
  disagreement on **at least one**. Add columns
  to distinguish intermediate results during
  a fresh forward search with the same cap.
  Compare filtering the ordinary proposals
  for that same disagreement, the next
  ordinary program, and keeping the original.
  All routes may retain up to 64 matches.
  Discard programs failing execution on the
  shown inputs or probes when checking a
  disagreement. On a missing second proposal
  keep the first. If there is no first proposal
  leave the search unchanged. Independently
  replay the expanded programs.
* Measure both wins and losses from **always**
  taking the first different program, the
  ceiling if the solver chose perfectly between
  them, and how often a new correct proposal
  exists beyond the entire ordinary menu.
  Never use the oracle to make a selection.
  Charge proposal attempts separately for
  any extra search. No timing claim.
* Predict more correct alternatives for a
  disjunction than one probe. At 10k require
  at least two points available over the first
  answer and one on longer programs for a study
  of learning which to keep. Before spending
  on an additional search require a further
  0.50 points of opportunity over filtering
  that same disagreement, with a positive
  lower paired 95% bound by source. Otherwise
  prefer filtering alone if it clears the first
  threshold. Check 50k for the direction.
  No tune, dev or test. Evidence in
  `checkpoints/learning-value-20261221/`,
  prefix `d28px`. 2026-12-30 Pacific.
