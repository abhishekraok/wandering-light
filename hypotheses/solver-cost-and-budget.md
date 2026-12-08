# Which cost units make search and learned solvers comparable?

**Conclusion.** Use elapsed wall time as the cross-solver cost, and report executions and solver-specific budgets alongside it. One nominal budget value never meant equal work across random, BFS and token solvers.

Legacy random and token predictors each ignored their budget before fixes. A baseline repair added actual random attempts, invalid-spec accounting and seed intervals. On one RTX 4090/WSL2 host, about 4.1 µs of a ~27 µs charged BFS execution was the function itself (15%). Search keys, copying and queue/visited bookkeeping accounted for the rest. At beam 64, full CUDA scoring was 8.2–10.3 ms across 90k to the nominal 125M policy (75.5M actual), while CPU time increased about 80×. The crossover was between the nominal 1M and 10M policies. Absolute numbers were load-sensitive and one-host only. The published 90k rollout ran on CUDA, on the CPU side of the crossover.

Sources [make-solver-baselines-comparable (#25)](https://github.com/abhishekraok/wandering-light/issues/25) · [inference and execution timing](../reports/inference-cost-20260830/README.md) · [metrics](../docs/metrics.md) · [compute-optimal TypedList policies](compute-optimal-typed-list-policy.md).
