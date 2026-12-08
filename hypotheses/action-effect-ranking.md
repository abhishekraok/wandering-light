# Can action effect embeddings let a policy use a new macro without retraining?

**Status.** Proposed. The fixed output head of the materialized solver has one row per action and supplies the baseline. The interchangeable head, parity test and zero-shot macro extension were unrun in this experiment.

The proposal scores legal actions by the dot product of an embedding of the desired state-to-target transformation and one of the action's effects, made by running it on sample inputs. Compare with a learned per-action lookup and, later, composition of action embeddings. Tests would first match the fixed head's 12/48 on d5–8 at equal capacity, then add a macro while freezing the policy and test ranking against certified optimal actions. A related program/I/O retrieval study addresses similarity rather than this search-time intervention.

Sources [replace-fixed-basis-action-head (#98)](https://github.com/abhishekraok/wandering-light/issues/98) · [rollout baseline](../reports/materialized-rollout-20260829/README.md) · [related program embedding study](../reports/program-embeddings-20261024/README.md).
