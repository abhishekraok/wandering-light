# Do extra candidates rescue the legacy TypedList solver?

**Conclusion.** The OPT-125M SFT→length-penalized GRPO checkpoint usually found near-shortest executables on shallow certified tasks. Most failures persisted under 16× more samples.

On 480 certified eval specs, exact-output solve rates at budgets 1 / 2 / 4 / 8 / 16 were 83.96 / 84.38 / 85.21 / 85.00 / 85.42%. The gain was seven tasks. On 496 original specs they were 85.48 / 85.08 / 85.28 / 85.69 / 86.29%. Mean solved length on the certified data was 1.83 vs. a 1.84 certified reference. The earlier 1.81 vs. 3.00 length gap mostly reflected inflated labels. An April run scored 417/496 (84.07%) under the earlier harness, where token budget was ignored. These are output-match scores and bound shortest-path accuracy from above. Three hash/order-sensitive basis functions differed from the versions the checkpoint saw.

Sources [legacy numbers](../docs/RESULTS_DETAILED.md#legacy-typed-list-line-2026-08-10) · [historical checkpoint and sweep](https://github.com/abhishekraok/wandering-light/blob/864ec0a/README.md) · [April raw summary](../results/20260420_163811/summary.json) · [relabelling and budget fixes](../reports/shortest-data-20260810/README.md).
