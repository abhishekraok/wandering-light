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

## What the teacher verifies

**Challenging mistakes recovers nearly all of the benefit at
about half the CPU.** Require a new fit to match the first
available *training* counterexample and all previous ones.
Restart until no new error appears, the example limit is reached
or the original 100k attempts are spent. Subtract each previous
search from the available budget. No corrections at inference.

| Teacher on the unsolved groups | Verified | 4+ steps | Wrong shown fit | Search CPU s | Full CPU s |
|---|---:|---:|---:|---:|---:|
| Ordinary | 30.42% | 32.63% | 48.52% | 82.12 | 96.26 |
| Spread extra pairs | 55.38% | 50.79% | 6.55% | 284.05 | 296.40 |
| Active counterexamples | 54.29% | 49.21% | 20.75% | 128.15 | 146.10 |

Verified mining coverage overall goes from 68.78% to 78.28%,
86.07% or 85.73%, respectively. The active teacher converts
23.87% of the remaining groups from an initial incorrect fit to a
verified program. The spread and active teachers spend 62.41%
and 65.33% of allowed attempts. Processing extra examples on
every candidate is expensive. Search time includes challenging
the answers, full time also includes the final grader. Some
overlap with proposal pilots on separate cores. Independent
grading agrees on 100% of returns. See
`launch/{teacher.py,ce-collect.sh}`, `ce-{ordinary,spread,challenge}.json`,
corresponding rows and times, and `audit-ce.json`. This measures
training coverage. Transfer requires a separate comparison.
