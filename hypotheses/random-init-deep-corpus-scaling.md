# Do scratch causal LMs gain reach from ten times more certified data?

**Conclusion.** The larger corpus and 10M/125M training runs were completed. No solver comparison survived. The 360M run never trained under the frozen 16 h limit.

`deep-corpus-v2` generated 313,438 witness-verified tasks from 2,400 new roots. The initial all-arm feasibility rule blocked launch because the checkpointed 360M projected to 17.282 h (17.333 h under the amendment). A per-arm amendment allowed 10M and OPT-style 125M random-init training. Both selected learning rate 3e-4 after three pilots and finished three epochs with validation CE 0.755 / 0.686 and token accuracy .752 / .761. The weights were lost without a model artifact. Evaluation never sealed because one d8 reference hit the 20M-state safety ceiling. The frozen test had zero accesses. Token-loss differences cannot answer the d5–8 solve-rate question.

Sources [build-deep-corpus-v2 (#54)](https://github.com/abhishekraok/wandering-light/issues/54) · [corpus manifest](../wandering_light/training/data/deep_corpus_v2/manifest.json) · [feasibility report and manifests](../reports/deep-corpus-v2-scratch-20260826/) · [surviving telemetry and incomplete evaluation](../reports/deep-corpus-v2-scratch-20260827-incomplete/README.md).
