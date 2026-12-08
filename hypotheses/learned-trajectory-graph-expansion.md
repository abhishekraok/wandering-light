# Can a value function allocate persistent graph expansion better than uniform search?

**Conclusion.** The TypedList graph had a usable search frontier. The proposed learned allocation comparison was never run. Certified distances took over measuring difficulty, while finding useful tasks remained a separate problem.

A guarded BFS over all 118 functions expanded each of four int, float, string and list roots through depth 6. Growth stayed about 5.8× per layer. Depth 6 reached 53,934–158,739 states per root in 6.9–25.6 s. The estimate that depth 8–9 reaches the practical single-root frontier was an extrapolation. This overturned both the original premise that exact labels were inaccessible and the later claim that deeper search would saturate. The proposed comparison was newly certified tasks per unit compute under value-guided, uniform and breadth-first expansion, training on exact distances plus frontier solver estimates. Multi-root persistent growth and that comparison stayed unrun. Separate distance and action probes did run later.

Sources [drop-proposer-one-persistent (#27)](https://github.com/abhishekraok/wandering-light/issues/27) · [certified deep corpus](../reports/deep-corpus-20260816/README.md) · [typed next-action and value probes](typed-policy-and-value-probes.md).
