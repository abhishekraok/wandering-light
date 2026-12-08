# Can an agent pursue the solver goal across campaigns without the owner managing each run?

**Tried.** The September goal asked an agent to improve a locally runnable solver, starting on CPU with at most one GPU campaign. It produced a runnable incumbent and several measured comparisons. One follow-up decision left it waiting about 17 hours. The campaign ended at the owner’s request with a written handoff. [Goal](../goals/g1.md) · [September handoff](../goals/g1-handoff-20260925.md)

A separate October worker carried out bounded training-split diagnostics, including a replay audit, beam-retention screens and cache profiles. The surviving measurements amount to roughly 30 CPU-minutes and include useful negative results and corrections. No improved solver coverage was established. The implementation and raw reports were archived off the main branch. [Campaign results](../docs/RESULTS_DETAILED.md#codex-janthu-campaigns-2026-10-02-to-2026-10-15-evidence-on-branch-ps-worker)

**Open.** These runs demonstrate execution of individual campaigns. They leave open whether a restarted worker can reliably choose the next productive question within a fixed budget. The September retrospective identified decision authority and restart from a durable record as gaps. [goal-mode-remove-instruction (#182)](https://github.com/abhishekraok/wandering-light/issues/182)
