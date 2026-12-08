# Can a type-masked encoder predict optimal actions or remaining distance?

**Conclusion.** An encoder helps predict actions once it sees the target and can compare aligned examples. A distance-only regressor learned some distance signal but did not improve move ordering.

On `deep-corpus-v1`, a type lookup scored mean rank 3.18/top-1 42.1% for the first action, where an unusually narrow type mask leaves 9.50 of 118 ops. One step inward the mask widens to 18.41, and the conv probe beats lookup by 16–25% on rank across the inward probes. At the last action the initial conv scored 3.43/42.1% against lookup's 4.80/22.3%. A 256-byte input deleted target bytes in 46.0% of tasks overall. Raising length to 1,024 bytes recovered 1.06–1.46 ranks at the target end, with no detectable gain at the input end. A 90,374-parameter encoder pooling aligned input/output pairs gained another 0.25–0.61 ranks across six probes and reached rank 1.79/top-1 71.0% at back k=2. Its back top-1 rates were 65–71%, versus 38–48% at the front. Narrow first-step masks and unequal learnability are separate effects.

The distance regressor reduced MAE from 1.232 (lookup) to 0.978 but missed by 1.66 / 2.08 / 2.51 at remaining distances 6/7/8. Its successor rank 3.35 was worse than the policy lookup's 3.18. These were oracle-state probes, with rolled-out policy performance measured separately.

Sources [replace-autoregressive-solver (#33)](https://github.com/abhishekraok/wandering-light/issues/33) · [initial policy](../reports/policy-probe-20260824/README.md) · [inward probes and data](../reports/policy-probe-depth-20260825/) · [value probe and data](../reports/value-probe-20260825/) · [truncation and pair encoder](../reports/policy-probe-untruncated-20260827/).
