# Does feeding proposed tasks back to the solver improve its curriculum?

**Status.** Unrun as a closed loop. The dual GRPO trainers alternated updates, and the current solver provided the proposer's reward. The solver continued to train on a fixed randomly generated dataset. The proposed treatment would route verified proposer tasks into the solver's training stream and track frontier coverage, against fixed-data training. The proposer was retired before the curriculum comparison.

Sources [close-proposer-solver-curriculum (#24)](https://github.com/abhishekraok/wandering-light/issues/24) · [proposer evidence](proposer-diversity-collapse.md) · [planned replacement](learned-trajectory-graph-expansion.md).
