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
