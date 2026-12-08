# Does verified world-witness authoring scale from 95 to 500 problems?

**Verdict.** Five Codex waves verified 486/500 from Python references and tests, in 48 minutes of elapsed time and 1.69M tokens. MBPP and CodeARC gave 234/236 and 229/234. LeetCode medium and hard gave 21/25 and 2/5, with fuel the common failure. New shared macros per wave decayed from 16 to 7/8/4/4, growing the canonical library from 94 to 133. [world-authoring-500 (#127)](https://github.com/abhishekraok/wandering-light/issues/127) · [Wave totals](../docs/RESULTS_DETAILED.md#world-authoring-500-127-wave-1-codex-authored-witnesses-on-the-wider-pool)

| Wave | Verified | Median expanded ops / macro tokens | Report and saved witnesses |
| --- | ---: | ---: | --- |
| 1 | 92/100 | 164 / 24.5 | [MBPP, CodeARC and LeetCode](../reports/world-authoring-20260910/) |
| 2 | 97/100 | 144 / 17 | [MBPP and CodeARC](../reports/world-authoring-20260911-w2/) |
| 3 | 99/100 | 151 / 20 | [MBPP and CodeARC](../reports/world-authoring-20260911-w3/) |
| 4 | 100/100 | 126 / 18.5 | [MBPP and CodeARC](../reports/world-authoring-20260911-w4/) |
| 5 | 98/100 | 128 / 16.5 | [MBPP and CodeARC](../reports/world-authoring-20260911-w5/) |

The probe plus wave 1 shipped as world v2 (183 tasks, 168 train/15 eval). All five waves plus the probe initially shipped as v3 (577 tasks, 522 train/55 eval). The later transfer audit excluded 11 eval behaviours with train witness or skeleton overlap. Current v3 has 566 tasks, 522 train/44 eval, a median 136 expanded ops, and byte-identical training data. About 127 further sampler-passing MBPP/CodeARC behaviours were identified and left unauthored by this campaign. [V2 manifest](../wandering_light/evals/data/stack_pbe_world_v2/manifest.json) · [Corrected v3 manifest](../wandering_light/evals/data/stack_pbe_world_v3/manifest.json) · [Canonical macros](../experiments/world_behaviours/macros.txt)
