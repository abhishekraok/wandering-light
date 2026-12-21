# Can action effect embeddings let a policy use a new macro without retraining?

**Status.** Proposed. The fixed output head of the materialized solver has one row per action and supplies the baseline. The interchangeable head, parity test and zero-shot macro extension were unrun in this experiment.

The proposal scores legal actions by the dot product of an embedding of the desired state-to-target transformation and one of the action's effects, made by running it on sample inputs. Compare with a learned per-action lookup and, later, composition of action embeddings. Tests would first match the fixed head's 12/48 on d5–8 at equal capacity, then add a macro while freezing the policy and test ranking against certified optimal actions. A related program/I/O retrieval study addresses similarity rather than this search-time intervention.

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
