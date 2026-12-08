# Do larger next-op policies solve more v4 behaviours per compute?

**Conclusion.** Scaling nominal 1m→2m→10m did little at the early CE-selected checkpoints. The 1m model was cheapest in wall time. The sweep leaves open what later checkpoints at matched epochs would do.

The v4-trained policies (655,836 / 2,045,660 / 6,288,412 parameters, two seeds each) used guarded beam 64 × depth 48 on 300 eval tasks, 60 per authored-witness-length bucket. Nominal 1m/2m/10m CPU graded coverage was .185/.175/.182 at 1,009/1,374/2,198 s. CUDA gave .185/.175/.180 at 887/940/1,074 s. At 1–5 ops, execution AUC was .315/.312/.315. Every best-CE checkpoint was epoch 1 or 2. Eleven of 43 behaviours were ever solved at those checkpoints. Later draw testing invalidated the claimed 44-op bounds check and a 28-op all-positive solve. The 10m seed-1 22-op capped sum passed 10,000 draws. Under the same recipe, later v4-only 1m epochs reached up to 94 verified tasks and verified 31- and 40-op catalogue witnesses, so the early scores do not bound the trained recipe.

Sources [compute-optimal-mark-28 (#101)](https://github.com/abhishekraok/wandering-light/issues/101) · [size-sweep report](../reports/compute-optimal-mark28-20260903/README.md) · [raw aggregate](../reports/compute-optimal-mark28-20260903/aggregate.json) · [later epoch numbers](../reports/world-plus-v4-policy-20260912/epochs.md).
