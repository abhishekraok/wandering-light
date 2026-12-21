# Can action effect embeddings let a policy use a new macro without retraining?

**Status.** New actions tested on traced programs below. The original materialized-solver experiment remains proposed. The fixed output head of the materialized solver has one row per action and supplies the baseline. The interchangeable head, parity test and zero-shot macro extension were unrun in this experiment.

The proposal scores legal actions by the dot product of an embedding of the desired state-to-target transformation and one of the action's effects, made by running it on sample inputs. Compare with a learned per-action lookup and, later, composition of action embeddings. Tests would first match the fixed head's 25.00% on d5–8 at equal capacity, then add a macro while freezing the policy and test ranking against certified optimal actions. A related program/I/O retrieval study addresses similarity rather than this search-time intervention.

Sources [replace-fixed-basis-action-head (#98)](https://github.com/abhishekraok/wandering-light/issues/98) · [rollout baseline](../reports/materialized-rollout-20260829/README.md) · [related program embedding study](../reports/program-embeddings-20261024/README.md).

## New actions without refitting, 2026-12-21 Pacific

Can we use a function that **never appeared as an action in the
learner's training data**? In the [traced experiment](traced-open-search.md)
we could reparse the entire archive and train again when
the vocabulary changed. A learner keeping only its parameters
may have lost that archive. Try predicting the missing rows
of its policy from the function itself. The idea combines
[learning action representations](https://proceedings.mlr.press/v97/chandak19a.html)
and [synthesizing classifiers for new classes](https://openaccess.thecvf.com/content_cvpr_2016/papers/Changpinyo_Synthesized_Classifiers_for_CVPR_2016_paper.pdf).
This tests a different solver and metric from the original proposal.

* Start with the ordinary conditional model fit on the
  [ungraded first submissions](traced-stream-learning.md) in
  shuffle 0. Supply only the [new function definitions](../experiments/traced_fragments/library.py)
  from the same history, with no counts, labels, reparse
  of past programs or demonstrations of the new functions.
  Grant both models the cost of discovering these functions.
  Also check the [fixed-size estimator](traced-stream-statistics.md)
  on the same paths if promising. Uses of components in the old
  solutions are allowed. This is transfer to new actions in
  one language.
* Feed every function, old or new, the same short, deterministic
  synthetic inputs appropriate to its declared argument types.
  Use only the inputs and returned values to describe a function
  with the existing task features or the
  [anonymous relations](traced-relational-transfer.md).
  Include signature and failure rate. Predict the new linear
  weights by a ridge projection from these descriptors to the
  old weights. Only the old weights supervise the projection.
  Test interpolation by nearest effects as a control. Compare
  with using the mean of the weights of constituent operations,
  shuffled predictions, a constant price and a full refit.
* Keep old prices unchanged. Give new actions an initial cost
  of 13 and subtract twice their projected logit. Try half,
  full or double strength, regularization 0.05 and 0.5 and
  constant costs 10 and 16 to check sensitivity. Charge feature
  computation for new actions once, score projection with
  each question. Measure time to construct the predictor
  separately from solve time.
* Use the same lifted, delayed search and 10% terminal joins
  with 10k and 50k attempts on tune, then 20 ms at 50k for
  survivors. Check that old prices always agree. I predict a
  one-point gain over leaving the vocabulary unchanged at one
  deterministic budget with positive change on 4+ and no loss
  at the other budget. Require a gain over a constant and
  shuffled assignment to credit the projection. Alternatively,
  look for 15% lower CPU and wall cost without losing accuracy.
  For survivors, test fresh held-out training groups by fold,
  extracting the vocabulary inside the fold. Require a positive
  paired 95% interval by source at covered cost to claim better
  accuracy. Give the control 25%, 50%, 100% more search if
  needed for coverage. No dev use for selection or locked
  test. Evidence in `checkpoints/traced-open-20261220/` in the
  main checkout.

### Testing generalization to new functions

**The constant-price control explains most of the gain.**
For each new action, average the learned coefficients of
the four nearest old actions using distances between
standardized anonymous input/output features. This won
the tune screen at 10k (68.04% → 69.42%, 4+ 54.87% →
57.52%) and held up at 50k (71.82% → 72.16%, 4+ 61.06%
→ 61.95%). Full retraining scored 69.07% and 72.16%.
Constant cost 13 scored 68.73% and 71.48%. The mean of
constituent weights reached 69.07% but slipped to 71.48%
at 50k. Computing both sets of probes took 0.93 CPU s.
The original prices agreed on 100% of checks. Under a
20 ms clock the nearest method and constant 13 both
scored 67.87%, vs 67.18% unextended, 65.98% shuffled and
68.90% refit. Timing varies. No win over the simple control.

| Held-out training sources | Solved | 4+ | Solver CPU s | Summed wall s |
|---|---:|---:|---:|---:|
| No new functions, 10k | 69.80% | 51.54% | 17.84 | 18.83 |
| Constant 13, 10k | 70.38% | 52.39% | 18.65 | 19.72 |
| Shuffled neighbors, 10k | 70.14% | 52.39% | 19.06 | 20.15 |
| Nearest effects, 10k | 70.43% | 52.53% | 18.54 | 19.58 |
| Retrain, 10k | 70.48% | 52.67% | 18.31 | 19.34 |
| No new functions, 12.5k | 70.09% | 51.97% | 20.62 | 21.74 |
| No new functions, 15k | 70.53% | 52.67% | 23.31 | 24.54 |

Each fold has a separate prior learner and library. Projecting
from effects adds +0.05 points [−0.35, 0.45] over constant,
+0.29 [−0.14, 0.73] over shuffled and +0.34 [−0.34, 1.06]
over 25% more search without new functions. Construction is
extra in this table. With KodCode-only training on other
families, nearest effects score 82.25% vs 81.69% constant
and 82.25% with 50% more search. The 4+ rate stays at
50.00% throughout. This does not justify extending to a
second estimator or dev. The stronger evidence for attaching
prices to new functions comes from [retaining their own
statistics](streaming-function-discovery.md).

The initial command and its first retry joined the final
control and the audit invocation on one line. That control
did not run in either attempt. Preserved in `failed-et/`
and `failed-et-retry/`, then completed separately. Every
final grade agreed with independent replay. See
`launch/{project.py,project-extra.py,effectrow.py,new-effects.sh,finish-effects.sh,grade-effects.sh,effect-clock.sh,effect-holdouts.sh}`,
`et*-agreement.json`, `ex-grouped.json`, `et-*.json`,
`ep-*.json`, `ex*-*.json` and `audit-{et,ep,ex*}.json`
in the campaign directory.
