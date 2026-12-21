# Can a teacher that challenges incorrect fits improve a cheap search?

## Before comparing teachers, 2026-12-20 Pacific

[Extended training search](traced-literal-invention.md#extended-training-search)
found verified programs on 58.03% of the problems still unsolved.
It used a cheap restriction on spurious solutions. When searching
on training tasks it required the program to satisfy more examples
than the eventual solver sees at inference. The earlier
[lifted teacher](traced-fragment-search.md#training-on-the-remaining-tasks-and-using-failed-fits)
and [cheap bootstrap learner](traced-fast-bootstrap.md) gave small
or negative gains from adding more solutions. This trial tests the
larger harvest and transfer to new **programs** at a fixed budget.

Compare the following teachers on the original remaining mining
groups at 100k proposals. Hold the inference vocabulary fixed at
the original lifted operations and 96 learned functions, with 10%
joins and delayed execution. No parameter invention for these
matched controls. Use the teacher trained on the original mining
labels. Its prices always see the original shown pairs only.

- Ordinary search with the original examples.
- Search with a spread of up to 16 examples including held-out
  *training* pairs. All output labels must pass the full grader.
- Also try active counterexamples to a failed search if enough of
  the misses are incorrect fits. A verified correct trajectory
  after challenging a spurious shortcut may be informative.
  Follow the counterexample-guided loop described in
  [Syntax-Guided Synthesis](https://people.csail.mit.edu/rishabh/papers/sygusFMCAD13.pdf).
  Compare total work, keeping per-task ceilings explicit.

**Distillation.** Add the newly verified trajectories to the
original mining programs. Initially keep the expression library
and refit the log-linear policy on all of the word counts, or
keep the originally fixed prices of the lifted operations.
Then expand learned words to their original trees and relearn the
library with the same size limit. Compare to the same fits without
the extra labels and with the ordinary teacher. Try mixing the
original policy with the refit. Also test labels from the new
constant teacher, dropping trajectories with unavailable words for
fair comparisons. Use L2 strength 16 with deterministic full-batch
optimization. Match total target mass when comparing different
data sizes, with a same-sized training subset control if the
distinction matters. This is retrospective learning on training
tasks only, never on grading outcomes of earlier evaluation tasks.

**Prediction.** Expect a large increase in verified trajectories,
and at least 1.5 points on ordinary solve rate at 10k or 20 ms
(50k ceiling) on tune with a positive change on 4+ steps.
Require no more than a 0.5 point loss at 50k and positive change
when the control spends any extra inference time as search (15k,
20k or 75k as needed). A speed win requires 15% lower solver CPU
and wall with no solve loss. Use the simplest within 0.5 points.
Separate the effect of the extra examples from additional mining,
and report all training costs separately. Use the held-out source
folds and check transfer from KodCode before considering dev.
Require a positive change over the original on the pooled folds
and at 4+ steps. No locked test. All raw data and scripts under
`checkpoints/traced-open-20261220/` in the main checkout.
