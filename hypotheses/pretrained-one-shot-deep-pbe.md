# Can completion-only pretrained SFT beat exhaustive search at d7–8?

**Conclusion.** Neither pretrained base solved any d5–8 task under the locked protocol. This tested one-shot completions with three epochs of SFT, leaving other objectives and random initialization open.

Using `deep-corpus-v1` and the same 96-task test cohort (12 per certified distance 1–8), OPT-125M and SmolLM2-360M verified 14/96 and 4/96 at 64 candidates, both 0/12 at each of d5–8. OPT was cheaper than BFS at d3–4. SmolLM2 had no cost win, and 42.4% of its candidates did not parse (OPT 0.4%). At d7–8 the SmolLM2 checkpoint spent a mean 211 basis executions without a solve. Exhaustive BFS spent 2.61M per task and verified 24/24. The shortlisted Qwen2.5-0.5B failed the single-4090 feasibility check, so it has no solve rate.

Sources [fine-tune-llm-deep-corpus (#50)](https://github.com/abhishekraok/wandering-light/issues/50) · [stronger-base report and run links](https://github.com/abhishekraok/wandering-light/issues/50#issuecomment-5413079290) · [cohort and comparison](../docs/RESULTS_DETAILED.md#deep-corpus-v1--solvers-on-the-held-out-cohort-96-tasks-12-per-distance-18).
