# Should a learner train with more functions than it can call?

## Before separating the training and deployment vocabularies

The [compression control](traced-keeping-new-functions.md#predictable-functions-still-deserve-shortcuts)
kept all training labels and dropped low-ranked
calls after training. Learning a larger vocabulary
can change which action gets credit in a solution.
A frequent operation buried inside a rare shortcut
might deserve a different price than the same
operation used alone. [Subclass Distillation](https://arxiv.org/abs/2002.03936)
learns additional labels for teaching a student.
Here the extra labels come from verified search
and we can keep the original policy. Compare
[earlier pruning](traced-retiring-functions.md)
and [choosing a smaller library](traced-diverse-inventions.md).

* Fix the deployment vocabulary at the first
  half of the usual 96 functions by estimated
  compression savings. Train with the full set
  and remove the second half from search
  without changing any prices. The direct
  control trains from scratch using just
  those same first 48. Check exact equality
  of callable definitions. Compare with the
  full learner as well. On the same practice
  data, report what happens if we drop all
  learned functions versus fitting ordinary
  actions alone.
* Use the same verified practice from the
  excluded-source comparison. Fit by PCG.
  At deployment allow 100k attempts, the 10%
  reserve and final fit for all. The cutoff is fixed independently
  of any test of reconstructibility. Confirm
  prices and regrade. As an additional check
  on the proposed mechanism, remove the unused
  actions from price normalization too. Report
  how often the common prices change.
* Expect training wide and searching with
  half the library to gain at least 0.25
  points over training at half size and to
  stay within 0.25 of full. Require at most
  0.50 points lost on 4+ and at most 0.25
  more wrong against either for a cost trial.
  Report 95% intervals paired by source.
  Stop this route if direct training works
  as well. No charge or dev claims from this
  screen. No locked test.
  Prefix `d28gs` in `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
