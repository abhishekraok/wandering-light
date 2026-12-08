# Can forward expansion produce genuinely long programs at practical offline cost?

**Conclusion.** Yes. Paying for BFS once per root creates many certified tasks whose per-task solution search is expensive. The depth cap explains BFS's step-function coverage.

`TrajectoryGraph.expand` over 240 TypedList roots generated 31,350 tasks with root-disjoint splits spanning all 12 input types. There were 4,800 each at distance 6 and 7 and 720 at distance 8. The generator expanded 40,697,654 states in 109 minutes, with 31,350/31,350 witnesses re-executing. On a held-out 96-task cohort, BFS needed 18.2/60.1 s per task to exhaust depths 6/7 and about 4.4M executions for the d8 cases. The d7 cap misses exactly the d8 cohort. Signed-zero defects forced distinct keys for expansion identity and target equality. Search preserves states with different possible successors, and labels take the minimum depth across answer-equal states.

Sources [generate-corpus-long-certified (#36)](https://github.com/abhishekraok/wandering-light/issues/36) · [re-certify-committed-shortest-path (#39)](https://github.com/abhishekraok/wandering-light/issues/39) · [deep corpus report](../reports/deep-corpus-20260816/README.md) · [BFS curve](../reports/deep-corpus-20260816/bfs_curve.json) · [witness verification](../reports/deep-corpus-20260816/verification.json).
