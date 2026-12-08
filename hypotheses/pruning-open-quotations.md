# Can pruning inside an open quotation reduce search while preserving shortest fits?

**Conclusion.** The combined guard improved the tested v3 BFS frontier by 4.30× at depth 4 and 9.09× at depth 5 with identical fits. The structural closure check preserves all fits for mark-free tasks. The body check can remove longer dead-code variants.

In the 40-task v3 audit, states per task fell 41,917→9,742 at d4 (78→39 s) and 1,001,797→110,266 at d5 (1,851→682 s). Shown/held-out fits and shortest programs were unchanged (1/40 and 7/40, no spurious shown-only fits). Replay pruned 0/705 open-mark states on v3 witnesses and 0/26,013 on v4. The closure rule rejects more open marks than remaining ops. The body rule rejects bodies that cannot execute on any argument stack, pruning 99.5% of sampled length-16 bodies and leaving branching ~18.8. Proposed stack-effect reach bounds lost 85 of v4's 220 closure-building witnesses or failed on a bulk `cat` counterexample. Those bounds were abandoned. Use guard off or closure-only for exhaustive variant counts.

Sources [prune-open-mark-states (#70)](https://github.com/abhishekraok/wandering-light/issues/70) · [guard report](../reports/mark-28-guard-20260901/README.md) · [raw guard comparisons and witness replay](../reports/mark-28-guard-20260901/).
