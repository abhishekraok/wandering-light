# Can execution-related programs and I/O examples be retrieved with a learned embedding?

**Original comparison.** On 65 held-out behaviours the learned encoder retrieved alternate implementations with 72.3% recall@10, against 45.9% for random weights and 41.0% for token overlap. Fixed character and token n-grams reached 34.1% and 34.4%. For I/O queries the first shown-passing candidate in the top ten passed hidden examples on 12/128 grouped holdout tasks and 10/45 official v4 tasks. The bank contained held-out answers.

**Corrected comparison, branch only (October 31).** The original training used record identity for positives and could treat another valid program as a negative. Retraining with execution agreement for both objectives and changing checkpoint selection gave 70.0% alternate-program recall@10, 12/128 grouped I/O successes and 9/45 official successes. The grouped total hides four gains and four losses. The original weights were deleted; the branch report identifies the corrected run and its artifacts.

The learned encoder supports alternate-text retrieval in this seed. Neither comparison establishes that it helps solve new tasks. That requires a candidate bank built independently of the test tasks, execution checks, the same fallback search and a matched time budget.

[Original report](../reports/program-embeddings-20261024/README.md) · [Corrected paired comparison](https://github.com/abhishekraok/wandering-light/blob/3dcba313dad6d2b24d11bd1c85ae52bc8232ad8c/reports/program-embeddings-20261024/README.md) · [semantic-program-embeddings (#189)](https://github.com/abhishekraok/wandering-light/issues/189)
