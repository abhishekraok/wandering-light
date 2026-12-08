# Does caching a list’s structural hash reduce end-to-end search time?

On 24 v4 training skeletons, three paired CPU runs used the same checkpoint and 100,000 executions per task. Caching the immutable list hash preserved per-task programs, terminations and search counts. Candidate/control process-time ratios were 0.967, 0.977 and 1.025. All three missed the required 0.90.

Park the change on this evidence. This clock included process startup, imports and model load. It does not isolate time spent hashing or establish a bound for a warm solver.

[Archived evidence](https://github.com/abhishekraok/wandering-light/blob/d8cb60578854197fe1e1f0a5646d1b3b06a91fff/reports/list-hash-memo-20261015/RESULT.md) · [list-hash-memo (#185)](https://github.com/abhishekraok/wandering-light/issues/185)
