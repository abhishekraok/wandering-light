# Can execution-related programs and I/O examples be retrieved with a learned embedding?

**December PBE verdict.** No detectable benefit, with a coverage ceiling. Archive this I/O front end for the fit-only bank on these skeleton-disjoint tasks. The bank held a correct program for only 4–6 of 120 tasks (four confirmed, two unresolved). Even perfect lookup with I/O's observed fallback solves would miss the registered three-solve gate once paired uncertainty is included.

**Original comparison.** On 65 held-out behaviours the learned encoder retrieved alternate implementations with 72.3% recall@10, against 45.9% for random weights and 41.0% for token overlap. Fixed character and token n-grams reached 34.1% and 34.4%. For I/O queries the first shown-passing candidate in the top ten passed hidden examples on 12/128 grouped holdout tasks and 10/45 official v4 tasks. The bank contained held-out answers.

**Corrected comparison, branch only (October 31).** The original training used record identity for positives and could treat another valid program as a negative. Retraining with execution agreement for both objectives and changing checkpoint selection gave 70.0% alternate-program recall@10, 12/128 grouped I/O successes and 9/45 official successes. The grouped total hides four gains and four losses. The original weights were deleted; the branch report identifies the corrected run and its artifacts.

The learned encoder supports alternate-text retrieval in this seed.

[Original report](../reports/program-embeddings-20261024/README.md) · [Corrected paired comparison](https://github.com/abhishekraok/wandering-light/blob/3dcba313dad6d2b24d11bd1c85ae52bc8232ad8c/reports/program-embeddings-20261024/README.md) · [semantic-program-embeddings (#189)](https://github.com/abhishekraok/wandering-light/issues/189)

## Frozen I/O front end, 2026-12-11

**Prediction before execution.** Archive for PBE. Disjoint components should leave few complete answers in a fit-only bank. Ranking can help only when an answer exists, and lookup spends time that the beam would otherwise use.

Compare the pinned CPU `solve.BEST` (including its own solved-program cache) with two front ends to the same solver. Give each task **1.000 s**. Within that clock, allow at most **100 ms** to try shortest programs first (text breaks ties) or encode the shown pairs and try programs by decreasing frozen cosine (bank order breaks ties). Check candidates by execution in either case. Return the first shown fit, else give the remainder to BEST. No hidden feedback. Grade after the timed pass on all shown and all withheld examples. Audit the entire bank separately, short-circuiting on a failed example. Allow 1 s per offline candidate, retain incomplete checks as unknown.

The [sample builder](../reports/program-embeddings-20261024/freeze_pbe.py) rebuilds 10,166 distinct programs from the corrected model's 9,702 fitted records. Recompute the embedding template and all-witness skeleton components jointly with the completed October scale export, joining aliases by ID too. Exclude every component touching any original split. Take the 60 shortest eligible witnesses then a seeded sample of 60 others, one per component, and mix their order. This favors reachable tasks. The target is this fixed mix. Use six shown pairs, a separate process and initially empty cache per arm, one Torch thread and serial timing with rotating arm order.

**Keep** only if against *each* control the embedding arm gains at least 3 hidden-verified tasks and the paired 95% interval excludes zero, or loses no net solves and cuts total wall time across all attempts by at least 10% with the upper 95% time ratio below 1. Otherwise archive. Bootstrap paired tasks within strata 10,000 times (seed 20261211). Check near-deadline outcomes and sensitivity to timing on identical fallback results. Repeat once in reverse arm order only if clock noise can decide the gate. Distinguish a ceiling on bank coverage from a failure to rank covered tasks.

**Outcome.** I/O verified 5/120 through the beam and 0 from the bank, against 6 for BEST and 6 for shortest-first (2 from the bank). Four early shown fits from I/O failed hidden grading. They saved 4.07 s against BEST, outweighing the total 2.98 s saving. The time clause of the keep rule credits these fast wrong exits. If reusing the rule, credit time savings only for hidden-verified answers. [Registered comparison of incremental solves and wall time on semantic-program-embeddings (#189)](https://github.com/abhishekraok/wandering-light/issues/189#issuecomment-7641826204)

Giving I/O every confirmed bank match while preserving its observed fallback solves would gain three against each control, with both paired 95% intervals including zero. Even treating both unresolved cases as retrievable leaves the paired lower bound at zero against BEST.

The net solve differences were −1 against each control. Neither paired 95% interval for total time included a 10% reduction. Discounting the 999.53 ms solve would tie I/O with BEST alone. Shortest-first's edge came from two bank solves offset by one fallback solve unique to I/O in that pair. Clipping timeout overhead leaves the verdict unchanged.

The 1 s timed pass ran on 16 logical CPUs. Launch load averages in `timing-meta.json` were 42.2/34.5/28.8. The bank audit (18:00–18:24 Pacific) overlapped the timed pass (18:02:43–18:10:31), departing from the registered serial timing. Every arm timed out on at least 111 tasks under contention. The back-to-back calls on each task and balanced arm orders kept exposure to contention roughly comparable. No timing repeat.

[Report and table](../reports/program-embeddings-20261024/README.md) · [Bank audit](../reports/program-embeddings-20261024/pbe.py) · [Timed solver](../reports/program-embeddings-20261024/pbe_compare.py) · [Paired readout](../reports/program-embeddings-20261024/pbe_readout.py) · [Per-task evidence](../reports/program-embeddings-20261024/pbe-pairs.jsonl)

In the main checkout, `checkpoints/embedding-pbe-20261211/` holds the frozen manifest, task payload and sorted bank, `fit.pt`, the ungraded and graded calls, coverage checks, phase metadata and readout. The ordered record and training-key digests matched the corrected run. The saved index's tensors matched its frozen weights. Each execution phase ran under the 12 GiB zero-swap scope. The manifest's dirty flag reflects the registration being written during materialization. The timing and audit commits were clean.
