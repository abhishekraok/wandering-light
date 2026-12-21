# Can a solver reuse operations to learn how to look at problems?

## Before collecting features, 2026-12-21 Pacific

A successful learner needs both a search strategy and something
to condition it on. The [conditional learner](traced-fragment-search.md)
uses manually chosen facts about inputs and outputs. Learning
operations helps only modestly. Here a program can be useful
without appearing in any solution. It can be a cheap question
whose answer tells the learner which operations to try next.

Use [property signatures](https://arxiv.org/abs/2002.09030) to
represent a task. Select the questions from the same executable
language as solutions using the verified training paths. Keep
only the relation of equality, validity and variation over the
shown examples. No handwritten test for a particular mathematical
operation. Select before looking at held-out results.

1. Execute applicable operations on each input column and the
   output, and on pairs with the output in either role. Measure
   equality with operands and the other column, agreement after
   a common transform, and whether results are constant. Use a
   few primitive literals as anchors where useful. Pool over
   argument positions. Try adding the learned vocabulary too.
   The outputs shown to the solver have always been observable.
   A probe is used only as a feature. It cannot place a target
   value in the solver's chart or suggest a solution.
2. Estimate which questions predict the operations in verified
   search trajectories. Rank groups by standardized association
   with operation counts or the residual after predicting with
   existing features. Compare to random choices and simple
   execution cost. Try 8, 24 or 64 probes and a full questionnaire
   if affordable. Refit the original log-linear price predictor
   with just these observations or including the original features.
   Match target mass, optimizer and regularization. Shrink the
   added standardized block by half or scale to match the average
   squared norm of the existing features. No grading during
   prediction. Include the cost of probing in the search budget
   and clock. Charge one attempt per actual argument binding to
   an operation and report the VM work separately.
3. Use the [verified active teacher](traced-counterexample-teacher.md)
   as the starting policy. Try the simpler student if it survives
   held-out checks. Control the action set, search and training
   labels. Estimate incremental training cost. Check 10k, 20 ms
   with 50k ceiling and 50k on tune. Allow cheaper controls more
   work (12.5k, 15k, 20k, 60k, 75k, 100k as needed). Repeat any
   promising timing contrast in both orders and confirm on held-out
   training groups and other sources before dev.

**Prediction.** Learned questions improve by 1.5 points on tune
at a matched budget with no 4+ step loss, or replace the manual
features within half a point and save at least 15% CPU and
summed wall. Attribute an effect to selection only for at least
one additional point or 15% savings at equal accuracy over the
control choices. Require positive changes on the pooled groups
including 4+ steps to claim a solve improvement. Otherwise retain
the simpler representation. Keep raw evidence, pilot code and
provenance in `checkpoints/traced-open-20261220/` in the main
checkout. No locked test or world-v3 evaluation.

## Cost of looking, 2026-12-21 Pacific

**The cheapest questions are competitive with the learned
choices.** A small set of operations selected by empirical
cost is enough to nearly recover the existing features on
tune. All these models learn from the same verified paths.
Each set has 24 probes. The standard model pays for the
existing features and no probes. Combined uses the normalized
feature block. Costs include executing the questions.

| Representation | 10k | 20 ms | 50k | 4+ at 50k | 50k solver CPU |
|---|---:|---:|---:|---:|---:|
| Standard | 71.48% | 67.70% | 73.88% | 64.60% | 12.13 s |
| Types and simple variation only | 68.38% | 63.57% | 73.54% | 61.95% | 14.42 s |
| Associations | 70.10% | 68.04% | 74.23% | 63.72% | 11.92 s |
| Residuals | 70.45% | 68.04% | 74.23% | 64.60% | 11.89 s |
| Cheap | 70.45% | 65.98% | 75.26% | 65.49% | 10.56 s |
| Random | 70.10% | 66.32% | 72.85% | 62.83% | 11.70 s |
| Cheap combined | 72.16% | 69.42% | 74.91% | 63.72% | 10.94 s |
| Cost-adjusted residuals combined | 70.79% | 65.98% | 73.88% | 62.83% | 9.68 s |

The association, residual, random and cheap sets account for
4.58%, 12.59%, 5.09% and 0.23% respectively of the measured
work of probing the entire action set. Replacing the standard
features with 8 or 64 association probes gives 68.38% or
71.13% at 10k. System load shifted during the 50k runs and
2.34% of timed calls returned late, all misses. Independent
grading agrees on 100% of returns. Recheck the cheap combined
deadline gain and the lower CPU from cost-adjusted probes
against fresh controls in both orders before claiming either.
No evidence to prefer the learned association criterion.

See `launch/{questions.py,signals-src/,replay-and-questions.sh}`,
`questions.npz`, `qs-*.npz`, `qs-{collect,fit-1}.log`, `sg-*.json`
and `audit-sg.json`.

### Repeats and held-out plan

Under 20 ms, same model and search, standard features alone
reach 67.35% and 66.32%. Replacing them with the cheapest
probes gives 69.42% and 67.35%. Combining both gives 69.42%
and 68.73%, mean 69.07% vs 66.84% and mean 54.87% vs 53.10%
on 4+ steps. At 50k the combined representation spends 0.27%
of its proposals and 1.40% of VM executions on the questions,
the replacement 0.25% and 1.34%. Measured solver CPU for the
combined policy was lower in the first order and higher in
the second, 10.57 vs 11.83 s and 12.73 vs 12.03 s. The apparent
speedup from cost-adjusted residual probes also disappears,
11.08 and 12.76 s. Late returns were 2.18% of the timed calls,
all misses. Independent grading agrees on every answer. See
`launch/first-contact.sh`, `sq-*.json` and `audit-sq.json`.

The combined version passes the deadline screen and the
replacement is a useful control. Follow both on all the same
held-out groups as the [full student](traced-counterexample-teacher.md).
Collect the cost rankings and train the classifiers independently
on every fold. Check 20 ms, 10k and 50k. Use the same features
and charge all probe attempts as before. Prefer the standard
version unless the gains hold up overall and on 4+ steps.
No support so far for doing more work to select questions
by correlation to the solution.

### Held-out comparisons

**The small improvement with cheap questions does not hold up
across budgets.** Each fold ranks operation costs on its own
training tasks and pays to query the selected operations on new
problems. The full student alone is the control.

| Input representation | 20 ms | 10k | 50k | 50k on other sources |
|---|---:|---:|---:|---:|
| Standard | 69.51% | 71.94% | 75.69% | 86.76% |
| Cheap probes | 68.29% | 70.97% | 74.72% | 86.20% |
| Combined | 70.09% | 72.48% | 75.26% | 85.35% |

With the combined features the changes are +0.58 points
[−0.29, 1.45], +0.54 [−0.20, 1.26] and −0.44 [−1.11, 0.24]
in the first three columns. At 20 ms the 4+ change is just
+0.14. The cheap probes alone lose 1.22 points at 20 ms
[−2.27, −0.19]. Solver CPU with both features is within 1%
of the standard model at all budgets. The full probe collection
before the first screen cost 27.47 CPU s. Keep the standard
learner. Intervals resample generating programs on held-out
training groups. The last column trains only on KodCode.

All grades independently reproduced. The stream runner landed
during this study. These cells have the stream disabled and
the same prediction and search routines. See
`launch/{qfold-train-a.sh,qfold-train-b.sh,cover-resume.sh,pairfold.py}`,
`qs*-cheap-24-*.npz`, `gq*-*.json`, `audit-gq*.json`,
`qs-collect.time` and `gq-grouped.json`.
