# Status

Project state and corrections to claims that other work depends on. Start in [hypotheses/](../hypotheses/) for individual research questions, attempts and outcomes.

Last updated 2026-12-30. [New session starting points](#future-work), [choosing practice and search budgets on traced dev](../hypotheses/traced-revising-practice.md#what-faster-training-buys-on-traced-dev) and [evidence for reusable functions](../hypotheses/traced-practice-horizon.md#the-longer-search-gains-beyond-direct-reuse-on-dev).

## What is true now

These rows summarize measured findings on `main`. See the [headline numbers](RESULTS.md), [historical tables](RESULTS_DETAILED.md) and [experiment records](../hypotheses/) for the underlying evidence.

| | | issue |
|---|---|---|
| **Stack machine** | Named bases are `mark-28` (`DEFAULT_BASIS`, and what the v3/v4 corpora and solvers run on), `executable-26` (pinned by the legacy `stack_machine_corpus` generator, and the basis the substrate measurements are stated in), and `full-52` (legacy CLI default for `stack_machine_bfs.py`'s non-summary path). Guards return a reason or `None`; illegal is an *absent transition*, not an exception. | [replace-typedlist-states (#42)](../../issues/42), [solver-build-quotations (#60)](../../issues/60) |
| **Identity is structural** | `value_key` builds nested tuples of str tags, ints and bools. No hash, no repr, no dict. Keys are byte-identical across `PYTHONHASHSEED`, pinned by a test running three seeds in subprocesses. | #42 |
| **Fuel** | Every first-order op costs exactly 1, so `fuel == len(program)` there. Combinators break it: `map` costs `1 + body x len(input)`. Totality rests on the guard, not on structure. | #42 |
| **Branching, stack machine** | first-order 18: `b_eff` 11.14, 3.464 bits/step. The bounded published protocol reproduces executable 26 at 13.38 / 3.742 / 7.3x growth, full 52 at 37.33 / 5.222 / 32.4x, and mark 28 at 23.11 / 4.530 / 22.5x. The older executable/full measurements were 13.32 / 37.28. The two live bases are pinned at this precision by `tests/test_stack_machine_pins.py`. | [replace-typedlist-states (#42)](../../issues/42), [solver-build-quotations (#60)](../../issues/60) |
| **`mark-28` reproduction** | Every requested measurement from solver-build-quotations (#60) reproduces: even-square sum 25 ops / fuel 106, its predicate 14 ops, recursive sum 33 ops / fuel 129. On the one-list frontier, quote-closed states are 721 / 1,842 at depth 3 and 6,298 / 37,312 at depth 4. This is implementation evidence, not an adoption result. The quote-closed frontier is pinned by `tests/test_stack_machine_pins.py`. | [report](../reports/mark-28-20260827/README.md), [solver-build-quotations (#60)](../../issues/60) |
| **`mark-28` corpus probe** | solver-build-quotations (#60) step 2, the gate on adopting it. **Not met.** Like-for-like at depth 5: combinator share moves **6.7% → 7.0%**, tasks running code at all do not move (12.4% both), for **10.5x the generation cost** (130 s → 1,364 s). At depths 2–4 the two corpora are *identical*. Quotation construction appears (0% → 4.3%) but is degenerate: bodies are 1–2 ops and **59 of 61 never execute what they built**. Cause: tasks are certified *shortest* and the families hand quotations over, so a built quotation can never beat a supplied one. **The lever is the generator, not the op set.** | [report](../reports/mark-28-corpus-20260828/README.md), [solver-build-quotations (#60)](../../issues/60) |
| **Stack corpus, v3** | `stack_pbe_v3` (Hub, see the v4 row) — 1,600 PBE tasks over **40 hand-written behaviours**, 1,160 train / 440 eval, **split on the behaviour** so none spans both halves. Generated behaviour-first: a person writes the problem and a witness, and the machine is asked to meet it. Inputs are numbers and lists of numbers drawn fresh per example — **15,550 distinct input stacks** against v2's 17, and **0%** of task inputs contain a quotation against v2's 36.6%. **87.5%** of witnesses build a quotation and use a combinator, against v2's 0.0% and 5.7%. Every task carries **8 hidden held-out examples**, so a candidate is graded on data it was never shown. Witness lengths 1–35, median 6.5. Witnesses are **authored, not certified shortest**; each is cross-checked against an independently written Python reference on 500 fresh inputs. **No solver has been run on it.** | [report](../reports/stack-pbe-v3-20260828/README.md), [pbe-generator-behaviour-first (#67)](../../issues/67) |
| **`mark-28` is forced once inputs carry no quotations** | Structural, and measured. No `executable-26` op puts an op *name* on the stack, so from a data-only root every reachable quotation is data — which `map` can only apply as the identity and which `filter` and `fold` reject. Depth-5 ball around four data-only roots: `executable-26` reaches 6,058 quotations, **0 executable**, and makes **33,468 legal applications** of `i`/`dip`/`map`/`filter`/`fold`/`ifte` of which **0 execute any op**; `mark-28` reaches 78,731 executable quotations and 2,289 working applications. This does not overturn #60's adoption gate, which measured the *harvesting* generator and whose own conclusion was "the lever is the generator, not the op set". Pinned by `tests/test_stack_machine_pins.py`: the `executable-26` half at depth 5, the `mark-28` half at depth 4. | [report](../reports/stack-pbe-v3-20260828/README.md), [solver-build-quotations (#60)](../../issues/60) |
| **v3 tasks are not under-determined** | Exhaustive `mark-28` sweeps from each task's input stacks, with every fit re-checked on that task's held-out examples. 40-task sample, fixed seed: at depth 4 **1/40** tasks admit a fit, at depth 5 **7/40** — and at both depths **0** admit a program that fits the shown examples while failing the held-out ones. **0** have a fit shorter than the authored witness, and every fit found *is* that witness. All seven are the 1–5 op floor (`sum`, `product`, `tail`, `double_each`, `square_each`, `keep_negative`); nothing with a 6+ op witness is reached. So 28 minutes of exhaustive `mark-28` search buys the easiest 17.5% of the sample and nothing else — BFS is used here as an auditor, not a solver. `experiments/stack_pbe_search_audit.py`. | [report](../reports/stack-pbe-v3-20260828/README.md), [pbe-generator-behaviour-first (#67)](../../issues/67) |
| **Guarding the open-quotation states** | Under an open `[`, `mark-28` captures every op as a symbol rather than applying it, so all 28 are legal where 13 were — the mechanism behind its `b_eff` of 23.11. `wandering_light/quotation_guard.py` reinstates a check at *search* level; the machine is unchanged, so no substrate measurement moves. **v3, 40 tasks, seed 17:** states per task fall **4.30x at depth 4** (41,917 → 9,742, 78 s → 39 s) and **9.09x at depth 5** (1,001,797 → 110,266, 1,851 s → 682 s), with per-task fits, held-out fits, spurious count and shortest fit **identical** to the unpruned run — still 1/40 and 7/40 tasks admitting a fit, still **0/40 spurious**. No authored witness is ever pruned: **0 of 705** open-mark prefix states across v3's 40 behaviours, **0 of 26,013** across v4's 220, by replay rather than by the sweep, which reaches only 7 of 40. Two arms, with different guarantees. **`close`** — more open marks than ops left — is fit-preserving outright (4.29x / 7.82x / 10.84x at depths 4/5/6), sound because no task carries a `MARK` in any input or output (0 of 1,600 v3, 0 of 8,800 v4), and says nothing about whether a body makes sense. **`body`** — the arm the issue argues for — prunes bodies that cannot run whatever stack they are handed (1.30x / 1.71x / **2.30x**), holding branching inside a quotation to **~18.8 against the 26 actions that extend a body** with **99.5% of length-16 bodies unrunnable** (99.3% and 19.85 if the alphabet also carries a finished nested quotation); it strengthens with body *length*, not depth. It never drops the **shortest** fit but does drop dead-code variants (`[ [ 0 null? ] drop ] i` is legal and is the identity), so **exhaustiveness claims should use `off` or `close`**. A stack-effect bound on how deep a body reaches was tried twice and abandoned as unsound: consumer-only loses 85 of v4's 220 closure-building witnesses, and adding the remaining budget still loses `[ (1 1 1 1 1 1 1) ] [ add add add add add add ] cat i`, because `cat` widens in bulk. **No solve rate here**: what a fixed *node* budget buys is [rerun-baselines-v4 (#85)](../../issues/85)'s measurement. The length-16 prune rate and surviving branching are pinned by `tests/test_stack_machine_pins.py`. | [report](../reports/mark-28-guard-20260901/README.md), [prune-open-mark-states (#70)](../../issues/70) |
| **Stack corpus, v4** | `stack_pbe_v4`: **8,800 tasks over 220 hand-written behaviours and 215 skeletons**, 7,000 train / 1,800 eval, **83,488 distinct input stacks** against v2's 17. Witness lengths 1–253 ops, median 43 against v3's 6.5; **76% carry a branch**. Every behaviour is its own inseparable group, so any split is possible; split is on the *skeleton*, and no behaviour or shape spans both halves. Shown examples may not hold list length fixed, which closed v3's most-repeated memorisation (`uncons drop i` on `last`: 1 of 40 → 0 of 40). Behaviours carry a tuple of witnesses, all verified. 180 of the 220 were written by `gpt-5.6-sol` via Codex against a brief, in two staged passes; every one is a literal entry checked against an independent Python reference on 500 fresh inputs, and an independent signature audit over 8,473 shape-compatible pairs found **zero** two behaviours computing the same function. Payload on the Hub: `abhishekraok/wandering-light-stack-pbe-v4`, revision `00c2a9996d32df8d1894b45f4246a66b6df46c25`. **No solver has been run on it.** | [report](../reports/stack-pbe-v3-20260828/README.md), [pbe-generator-behaviour-first (#67)](../../issues/67) |
| **Stack corpus, world v3** | `stack_pbe_world_v3` (Hub, manifest at `wandering_light/evals/data/stack_pbe_world_v3/`): **566 tasks over 566 world-authored behaviours** (275 MBPP, 226 CodeARC, 65 LeetCode easy/medium/hard), one task per behaviour, **522 train / 44 eval** by a deterministic hash of the behaviour id (10%), less 11 eval behaviours whose program or skeleton already appears in world-v3 train or v4 train (removed at Hub revision `3c05f57`, found by [world-plus-v4-policy (#134)](../../issues/134); train split byte-identical, so the hash split alone does not keep skeletons out of eval), 6 shown examples and a median 21 held-out; 12,620 distinct input stacks, median witness 136 `mark-28` ops. It is the probe's 91 witnesses plus the five Codex-authored waves of world-authoring-500 (#127), every program expanded through the **canonical 133-macro library** (`experiments/world_behaviours/macros.txt`, one body per concept, every macro tested), macro form kept in `Task.macro_program`; no input is shown and held out at once; every row is labelled by execution and re-graded solved. v1 (91, train-only) and v2 (183) stay published and pinned. Examples come from a sampler that treats the properties the given tests share (sorted, distinct, sign, an index inside its list) as **hypotheses**: 60% of candidates keep them all, the rest break one on purpose, and no output value may dominate the set; this is what makes the held-out sets discriminate (the shortcut `dedup sort` passed every original example of both sorting behaviours and fails 3–6 of 27 sampled ones; eleven of v1's MBPP witnesses had matched the reference only on the hypothesis domain and were repaired to replay it). | [world-authoring-500 (#127)](../../issues/127), [stack-pbe-world-v1 (#120)](../../issues/120), [library-hygiene (#124)](../../issues/124), [Hub v3](https://huggingface.co/datasets/abhishekraok/wandering-light-stack-pbe-world-v3), [Hub v2](https://huggingface.co/datasets/abhishekraok/wandering-light-stack-pbe-world-v2), [Hub v1](https://huggingface.co/datasets/abhishekraok/wandering-light-stack-pbe-world-v1) |
| **Corpus inspection** | Hub viewers serve exactly the manifest-declared splits for stack PBE v3/v4 and deep corpora v1/v2; every split's row count matches its manifest. The v4 overview is a deterministic one-file report generated from SHA-verified pinned payloads, with corpus composition, split leakage, scaffolding and a filterable behaviour table. | [overview](../reports/stack-pbe-v4-20260830/index.html), [v3](https://huggingface.co/datasets/abhishekraok/wandering-light-stack-pbe-v3), [v4](https://huggingface.co/datasets/abhishekraok/wandering-light-stack-pbe-v4), [deep-v1](https://huggingface.co/datasets/abhishekraok/wandering-light-deep-corpus-v1), [deep-v2](https://huggingface.co/datasets/abhishekraok/wandering-light-deep-corpus-v2), [look-at-data (#78)](../../issues/78) |
| **Trajectory graph explorer** | The local FastAPI/Cytoscape app indexes corpora on disk, samples a task on startup, and explores bounded witness and compatible-function expansions without loading the whole corpus into memory. The canvas supports responsive pan/zoom, readable expanded layouts, path tracing, and selection inspection. | [trajectory-graph (#38)](../../issues/38) |
| **What the basis costs in shared code** | On `mark-28` a witness's median share of 8-op windows that *another* witness also contains is **79.8%** — 66.7% among the 40 behaviours written before this was measured, so it is the basis, not the catalogue. Twenty-eight ops, no local variables, every non-trivial program a fold around a hand-rolled accumulator. Eval witnesses share a median **76.8%** of their windows with train witnesses. This bounds what a held-out score on this corpus means: success is evidence of **composition**, not of invention. `experiments/stack_pbe_scope.py`. | [pbe-generator-behaviour-first (#67)](../../issues/67) |
| **A wall in `mark-28`** | Five behaviours that resisted a first attempt do have witnesses — parameterized take/drop 50 ops, unequal-length interleave 53, ascending sort 118, stable sort over key/payload pairs 206, median 253. One does not: flat-point `bounding_box`, whose fold state needs a pair phase, a current coordinate and four extrema at once, and with no rotation, deep-pick or destructuring op every update becomes nested `cons`/`uncons` reconstruction. Recorded as a wall in this basis, **not** as proof of inexpressibility. Separately, stable sort on bare integers is *unobservable* rather than unwitnessable: with equal elements indistinguishable there is nothing an example can pin down. | [pbe-generator-behaviour-first (#67)](../../issues/67) |
| **BFS on `stack_pbe_v3`** | First solver numbers, and the first in this project graded on data the solver never saw. A backend sees only a task's shown examples; `wandering_light/stack_pbe_eval.py` grades what it returns on the 8 held-out ones. Forty eval tasks at three node budgets: **0/40 at 1,000**, **3/40 (7.5%) at 10,000**, **11/40 (27.5%) at 100,000** — 10x the budget for 10x the wall clock and ~3x the solves. At 100,000 BFS gets **every** 5-op behaviour in the sample and essentially nothing at 6+ ops (`maximum` 0/6, `abs_each` 0/4, `minimum` 0/2, `sum_both` 0/7): the same step function `deep-corpus-v1` shows, with the wall between 5 and 6 ops. A shown-only grader would have reported **+2.5 points** at every budget, from one task where `uncons drop i` returns the last element of a *two-element* list by accident. **No language model has been run**: no credentials on the machine. | [report](../reports/stack-pbe-baseline-20260829/README.md), [pbe-generator-behaviour-first (#67)](../../issues/67) |
| **A language model on `stack_pbe_v3`** | `gpt-5.6-terra` at reasoning effort high, one sample per task, whole eval split: **377/440 (85.7%)** against BFS's 39/440 (8.9%) at a 10,000-node budget and 11/40 (27.5%) at 100,000 on a sample. It does not see BFS's 5-to-6-op wall — `abs_each` 34/40 and `minimum` 29/40 are 16-op programs with a nested `ifte` inside a combinator body, roughly 10^20 nodes of search. **Its shown-only number is 2.7 points high against BFS's 0.7** on the same 440 tasks, but the gap is coverage, not strength: among the tasks each fits on the shown pairs, terra memorises 12/389 (3.1%) and BFS 3/42 (7.1%). A stronger solver reaches more tasks whose held-out pairs carry little evidence, so the aggregate gap grows with reach (on v4's 142 BFS-fit tasks astra memorises 17, BFS 22). All 12 memorisations land on `maximum` (6), `minimum` (4) and `last` (2) — the branch-bearing behaviours. A local `qwen3:30b-a3b` scores 25.0% on the 40-task sample, level with a 100,000-node search and with the same early wall. 85.7% says the forty behaviours are **too easy to carry an LLM benchmark**, which is the number that should aim the next catalogue. | [report](../reports/stack-pbe-baseline-20260829/README.md), [pbe-generator-behaviour-first (#67)](../../issues/67) |
| **The best free solver arm is search-equivalent** | Four local models on one RTX 4090 against the same forty v3 eval tasks. `qwen3:30b-a3b` (MoE, ~3B active) wins at **22.5%**, which sits on top of a **100,000-node BFS's 27.5%** and far below `gpt-5.6-terra`'s 82.5%. `gpt-oss:20b` and `qwen3-coder:30b` are worse; the dense `qwen3:32b` is unusable at **5.1 tok/s** because 20 GB of weights plus a 32k KV cache exceeds 24 GB of VRAM — on this card MoE is the only workable shape. So a free regression arm exists, and it measures roughly what search already measures. The tag `qwen3:30b-a3b` is ollama digest `ad815644918f`, the same blob as `qwen3:30b-a3b-thinking-2507-q4_K_M` (checked 2026-09-03), so this is already the July-2025 thinking weights. Separately: bound a local generation by **wall clock, not tokens** — a 4,096-token cap drops the same model to **5.0%** by truncating it mid-thought, while a 300 s deadline costs one task of forty at the same wall clock. | [report](../reports/stack-pbe-baseline-20260829/README.md) |
| **Branching, `wl-core-v1`** | 118 functions, 20.52 applicable, 4.292 bits/step. Type masking is worth ~3.9 bits, slightly better than #33 assumed. | #33 |
| **Comparable solver baselines** | One frozen cohort is shared across solvers and random seeds, and every ground-truth spec is validated before sampling; invalid specs fail with their source indices. The primary comparable cost is `wall_clock_seconds` — the timed solve call, the only unit that charges model inference — recorded with the evaluation host, and never comparable across hosts (seed aggregation refuses mixed hosts). `basis_function_executions` stays as the hardware-independent diagnostic: one per compatible BFS/rollout op tried, or the full length of each parse-valid random/LLM candidate. Solver-native budget units stay explicit. Random search samples uniformly from declared path lengths with per-task seeded RNG; its success-rate and execution-cost CIs bootstrap whole seed results. Deterministic/unseeded solvers report no seed CI. Ordinary `pytest` excludes the two `network` model-download tests. | [comparable-solver-baselines (#25)](../../issues/25) |
| **Substrate comparison** | Both bases generate new behaviour at ~the same rate under composition — 5.87x/op against 5.77x. The stack machine's win is price: 73% of choice bits become new behaviour against 59%. It pays a **median 2.00x in program length**. | #42 |
| **`deep-corpus-v1`** | 31,350 tasks, certified distances 1–8, 240 roots, split by root. BFS solve rate is a **step function**: 100% up to its depth cap, 0% beyond. Distance-8 answers cost it ~4.4M executions. | [#37](../../issues/37) |
| **`deep-corpus-v2`** | 313,438 fresh certified tasks from 2,400 roots, split 1,880 / 260 / 260 with zero root/task overlap across splits or with v1. All witnesses re-execute. The tracked 42 KB manifest carries corpus identity and pins per-root telemetry published separately at HF revision `36753a013f3a4e965892b33bc44a8cc0fd567d99`. | [#54](../../issues/54) |
| **Basis growth by MDL** | Degenerate. Accepted 400 words without converging, basis 118 → 518, corpus −36.4%, **search 42,631x more expensive at depth 6**. Every candidate clearing the bar is length 2. | [#41](../../issues/41) |
| **Policy probe, first action** | A lookup table on `(input type, output type)` reaches mean rank 3.18 and top-1 42.1%. Two byte-level encoders beat it by 10% on rank and tie on top-1. | [#33](../../issues/33) |
| **Policy probe, last action** | Learning pays here and barely does at the front: lookup 4.80 / 22.3%, conv encoder **3.43 / 42.1%** — 29% better rank, nearly double top-1. Masking is weaker at the back (25.88 functions produce a given output type against 9.87 consuming a given input type). Neither end degrades with distance. | #33 |
| **Value probe, distance-to-go** | Labels are free and exact: every witness prefix is an exactly labelled `(state, target, remaining)` point, 137,140 of them. A conv encoder reaches **MAE 0.978 steps** against a type-pair dict's 1.232 — learning pays 21% — but is off by **1.66 / 2.08 / 2.51 at remaining distance 6 / 7 / 8**, against a pre-stated bar of ~1. Train MAE 0.830 says representation-limited, not undertrained. As an expansion orderer `h` scores mean rank 3.35, *worse* than the policy lookup table's 3.18. | [#33](../../issues/33) |
| **Policy probe, inward** | The front/back asymmetry is a **first-step artifact**. `deep-corpus-v1` roots exclude `int`/`str`/`float`, so a task's input type is rare and masks to 9.50 of 118 functions; one op later states collapse onto `int`/`float`/`str` and the mask widens to 18.41, settling at 19.90. The back is flat at 25.87 → 26.87. So the dict matches the encoder at `k=0` only; at `k=1,2` on both ends the conv encoder beats it by 16–25% on rank and 23–88% on top-1. | [#33](../../issues/33) |
| **Policy probe, untruncated** | The published encoder cut `input + "\0" + output` at 256 bytes, overrunning on **46.0%** of tasks — and truncation eats the *target*, so it starved only the end that needs one. The identical model at 1024 bytes moves the back probes **+1.06–1.46 mean rank and +14.6–17.2 top-1** and the front probes not measurably (+0.03–0.06, inside seed spread). Encoding a task as its 3–16 **aligned example pairs** beats the widened encoder at all six probes by **+0.25–0.61 rank**, including the two where nothing was truncated; ablation puts 92–109% of that on the cross-item pooling and nothing on the type tag, at **90,374 parameters against the published 90,582**. Bits saved over the type mask: front **1.29–1.79**, back **3.08–3.25** — at d=7 that is ~500–5,900x against ~7.1M x. Best back is **1.79 rank / 71.0% top-1 / 1.35 bits/step**, the strongest policy number in the project. Witness labels, 3 seeds, paired. | [#33](../../issues/33) |
| **Learned solver, run 1** | Pretrained `facebook/opt-125m`, 3-epoch SFT: 14/96 at k=64 on held-out. Cheaper than BFS at distances 3–4; **0/12 at every distance 5–8**. | [#50](../../issues/50) |
| **Learned solver, run 2** | Pretrained `HuggingFaceTB/SmolLM2-360M`, same corpus and locked 3-epoch protocol: 4/96 at k=64, no cost win at any distance, and **0/12 at every distance 5–8**. A stronger pretrained base did not move the target number. | [#50](../../issues/50) |
| **Materialized-state rollout** | A 90,374-parameter aligned-pair policy trained on every discovery witness prefix and selected beam 64 on validation. On the exact held-out cohort from [fine-tune-llm (#50)](../../issues/50), it solves **60/96 overall and 12/48 at d5–8**: 7/12 at d5, 5/12 at d6, then **0/12 at d7 and d8**. At d5–8 it averages 6,238 executions; BFS under the same mean capped spend solves 1/48 and needs **10.74x** the total executions to reach 12/48. In wall-clock — which charges the policy's inference, execution counting does not — the matched-solve advantage is **~4.5x**: rollout runs at ~13.0k executions/s including scoring (48 x 0.4797 s ≈ 23.0 s, `test/summary.json` beam-64 d5–8 `mean_seconds`) against BFS's ~30.7k executions/s (3,214,899 / 30,733 ≈ 104.6 s, `bfs_reference.json` totals; cross-run timing on the same host). The recorded d7–8 witness survives in 24/24 beams after depth 1, 2/24 after depth 5, and 0/24 after depth 6: materialization beats one-shot, while the remaining horizon is consistent with exposure bias. | [report](../reports/materialized-rollout-20260829/README.md), [solve-step-by-step (#55)](../../issues/55) |
| **Why run 2 regressed** | Measured from the saved generations, not inferred: **42.4% of SmolLM2 candidates are unparseable against opt-125m's 0.4%**, essentially all invented function names (`f_sqrt` for `f_abs_sqrt`, `str_to_int` for `int_to_str`, `list_sort`) because the prompt never states the 118-name vocabulary. But conditional on parsing it is still 3.5x worse (0.28% vs 0.98%), so vocabulary is not the whole gap. **Pretrained priors are a liability on an arbitrary closed vocabulary** — which is why #54 tests random initialisation rather than a better pretrained base. | #50 |
| **Scratch solver follow-up, `deep-corpus-v2`** | The two feasible arms **trained**, and the study still has **no result**. 10M and OPT-style 125M each completed three LR pilots and a three-epoch final, both selecting `3e-4`; final loss 0.755 and 0.686, token accuracy 0.752 and 0.761, 92,085 optimizer steps each. Eight W&B runs preserve **5.630 h** of telemetry (trainer-reported 4.860 h). Then it was lost: weights-only checkpoints went to staging under `/tmp`, `push_to_hub=false`, `hub_model_id=null`, and **neither final run has a model artifact**, so the weights are gone with the worktree. Validation never sealed — one distance-8 BFS task hit the fixed 20M ceiling and the validator refused. **Frozen-test access stayed at 0.** So there is no solve rate at any distance, no parse diagnostics, no capacity comparison and no scaling conclusion. The 360M arm remained deferred at **17.333 h** against the frozen 16 h cap. Per owner instruction the lost runs will not be retrained; resuming needs recreated weights and a freshly frozen protocol. | [report](../reports/deep-corpus-v2-scratch-20260827-incomplete/README.md), [build-deep-corpus-v2 (#54)](../../issues/54) |
| **Undirected expansion drains, `wl-core-v1`** | 300 uniform-random walks of length 40 from each of six root types land on **43–56 distinct endpoint states**, with a near-identical endpoint type mix whatever the walk started from. Against a depth-6 ball of 233,585 states, an 80-step walk lands **within 6 of the root 99% of the time, modal true distance 2** — the same distribution a 4-step walk gives. Mechanism: 37 of 118 ops output `int` and 27 output `bool`, and applicable ops span 3 (`bytearray`) to 29 (`str`), so motion runs downhill into low-out-degree scalar types. The modal endpoint `TL<int>([0,0,0,0,0])` has a depth-4 ball of 297 states against the root's 5,559. `experiments/walk_collapse.py`. | [#55](../../issues/55) |
| **Undirected expansion diffuses, stack machine** | The opposite pathology, on both live bases. `executable-26`: **300/300 distinct endpoints** at walk length 40 and 80 from each of four roots; inside the depth-5 ball 87% at 6 steps, 17% at 20, **0% at 80**; endpoint out-degree 12.3–12.6 ≈ `b_eff`. Literals are always legal, so the stack grows ~0.36 items/step (15.5 deep at 40, 29.5 at 80): a walk buries its origin rather than forgetting it. `mark-28` unguarded is worse — out-degree ~24, **726,064** states at depth 5 from the empty root against 9,503, and **54–58% of walks end inside an open `[`**. Under the [#97](../../issues/97) guard the stack stays shallow (8–10 at 40, 12–13.5 at 80) because `]` folds everything above the mark into one list, yet endpoints are still 300/300 distinct and 0–1% sit inside the ball at 80: the junk moves into nested lists, not off the stack. `experiments/walk_collapse.py --stack`; the empty-root `executable-26` ball reproduces #41's pinned 9,503. | [report](../reports/walk-collapse-stack-20260908/README.md), [#60](../../issues/60) |
| **What that licenses** | Both substrates defeat *undirected* expansion past the BFS horizon, for opposite reasons — one cannot leave home, the other cannot come home. Both measurements use a uniform-random walk policy, so they bound undirected expansion only. Directed mechanisms do reach further, on rows of their own: `gpt-5.6-terra` clears BFS's 5-to-6-op wall on `stack_pbe_v3` (**377/440** against BFS's 39/440, above), and the `mark-28` beam verifies 31- and 40-op catalogue witnesses, on v4 data alone once searched past the epoch validation CE selects ([world-plus-v4-policy (#134)](../../issues/134), below; the 44-op solve of [compute-optimal-mark-28 (#101)](../../issues/101) was a shortcut, see Superseded). What is still assumed rather than shown is that a *macro-op library* does — the question of [highway-construction (#96)](../../issues/96). The one library measured so far does not: the top-down authoring library raises the closed-form v4 search cost on every witness-length bucket up to 20 ops, so the open case is a library mined from v4, not this one ([macro-compression-check (#144)](../../issues/144)). | [#55](../../issues/55) |
| **Rollout debugger** | `wandering_light/rollout_debugger/`, keyboard-driven, serving the `deep-corpus-v1` test split against the public issue-55 checkpoint (Hub revision `009cb81`). It shows the **production** search: `RolloutPredictor.search_with_cost` takes an optional `RolloutObserver` that is reported to and never consulted, so an observed run and an unobserved one are the same run — asserted directly, and again against the real checkpoint under `-m network`. The encoding panel calls the policy's own `pair_batch`; nothing is reimplemented. A session is eager and ships whole (**456 KiB gzipped** at beam 64, depth 8), so stepping is a client-side index move; raw logit rows are excluded by default and fetched per node on demand (3–5 ms). Drive mode applies the policy's rank-1..9 compatible actions from `asdfghjkl` with `w` to undo, on the loaded task only. Two 2D views over the policy's own pooled 192-d `(state, target)` encoding: replay uses PCA anchored at φ(target, target); drive uses a fixed input→target axis, where x is fraction of the way to solved (PCA would move points as the fit grows). The page is driven in headless Chromium by `tests/test_rollout_debugger_browser.py`. | [interactive-rollout-debugger (#72)](../../issues/72) |
| **Stack debugger** | `wandering_light/stack_debugger/`, the same instrument for the `mark-28` beam on the `stack_pbe_v4` eval split (1,800 tasks, Hub payload against the committed manifest), against the compute-optimal-mark-28 (#101) weights (`2m-s1` by default, local or the archived W&B artifact). `beam_solve` takes an optional `BeamObserver` that is reported to and never consulted, asserted by `tests/test_stack_debugger_trace.py`. A state is the product of the k shown examples' stacks, drawn as chips with an open `[` as a dashed group; the tape is all 28 ops on every node with the machine's verdict and reason, then the ranking's verdict (kept / seen / guard close / guard type / cut / fit). Sessions ship whole — **~1 MB gzipped, 23 MB raw at beam 64 × depth 48**, ~9 s to build on CPU, dominated by the search itself; the map costs nothing extra because the scorer keeps the pooled rows it already computed. Three modes: replay, drive (`asdfghjkl` apply rank 1–9, `Enter` any legal op), and play, which steps the authored witness or the found program through the machine and opens each `map`/`fold`/`ifte` into its inner frames, checked against the machine's own result. Driven in headless Chromium by `tests/test_stack_debugger_browser.py`. First thing it shows: on v4 the witness prefix leaves the beam at **depth 2** on every task probed, with its next op ranked 4th–6th. | [stack-rollout-debugger (#115)](../../issues/115) |
| **Execution and inference cost** | The basis function is **~15%** of a charged `basis_function_executions` unit (4.1 us of 27 us); the rest is `search_key()` and search bookkeeping. Policy scoring at beam 64 scales ~linearly on CPU (~80x from 90K to 125M params) and is **flat on CUDA** (8.2-10.3 ms across the same range), so the device crossover sits between **~1M and ~10M parameters** and inference latency does not bound model size on GPU. The published rollout run used `device=cuda` at 90,374 params, on the CPU side of that crossover. Load-sensitive; reproduce with `experiments/inference_cost.py`. | [report](../reports/inference-cost-20260830/README.md), [compute-optimal-policy-size (#80)](../../issues/80) |
| **`gpt-5.6-luna` on `stack_pbe_v4`** | v4, 40-task seed-17 eval sample, effort high, one sample per task: **15/40 (37.5%)**, shown-only 45.0%, 3 memorised. The same model on v3's 40-task sample under the same protocol: **30/40 (75.0%)** (terra scored 82.5% there). So the prediction pre-registered in #85 resolves: the frontier number **halves** luna-against-luna, and the sample is the easy end of the split (median witness 26 against 40). Solves sit below ~40 ops — 14/26 under, 1/14 at or over — and 18 of the 22 failures are programs that do not run. One of the 15 is the `aligned_matches` sampler shortcut (below), so **14/40** computes the behaviour. One memorisation pushes a hard-coded list matching a shown output. Quoted with the number: median 8-op-window overlap between witnesses is 79.8%, so success is composition, not invention. | [report](../reports/stack-pbe-v4-baseline-20260901/README.md), [rerun-baselines-v4 (#85)](../../issues/85) |
| **`qwen3:30b-a3b` on `stack_pbe_v4`** | v4, the same 40-task seed-17 sample, 300 s wall-clock deadline: **6/40 (15.0%)**, shown-only 15.0%, 0 memorised, 3,381 s — against 9/40 (22.5%) on v3's sample under the same deadline. Solves are 4/8 at ≤7 ops, 2/6 at 8–15, **0/26 at 16 ops and above**; no request hit the deadline; 30 of 34 failures are programs that do not run. The free local arm still exists on v4 and reaches nothing past 15 ops. The tag `qwen3:30b-a3b` is ollama digest `ad815644918f`, the same blob as `qwen3:30b-a3b-thinking-2507-q4_K_M` (checked 2026-09-03), so this is already the July-2025 thinking weights. | [report](../reports/stack-pbe-v4-baseline-20260901/README.md), [rerun-baselines-v4 (#85)](../../issues/85) |
| **`gpt-oss:20b` on `stack_pbe_v4`** | Same 40-task seed-17 sample, 300 s deadline, reasoning effort high via ollama's `think`. Two runs. At ollama's default 32,768-token context: **6/34 (17.6%)**, cut by a 2 h GPU window, and the number was the window's, not the model's — **23 of 34** answers hit the context limit mid-thought and every one is empty; the 11 that finished solve 6. At the model's 131k limit (`--ollama-num-ctx`), full sample: **9/40 (22.5%)**, 0 memorised, 222 s/task, and now the 300 s deadline binds instead — **21 of 40 time out**, the 19 that finish solve 9. One of the nine is the `aligned_matches` sampler shortcut, so **8/40** computes the behaviour; all real solves are ≤16 ops. Same-task verdicts flip both ways between the runs at temperature 1, so 6/34, 9/40 and qwen3's 6/40 are inside each other's noise. **The free local arm stays search-equivalent on v4** — gpt-oss lands where qwen3 and a 100k-node BFS land, at 2.6x qwen3's wall clock, with the clock rather than the substrate as its failure mode. | [report](../reports/stack-pbe-v4-local-arm-20260902/README.md), [rerun-baselines-v4 (#85)](../../issues/85) |
| **Frontier effort curve on `stack_pbe_v4`, via `codex exec`** | Same 40-task seed-17 sample, one untooled sample per task, the API protocol funded by a subscription: `codex exec` with every tool feature off and the agent instructions replaced by one line (15.9k → 7.6k input tokens; the rest is tool schema Codex always sends, which fails closed; **0 tool attempts in 200 calls**). **Caveat, found in review after the runs:** the generator built a private `CODEX_HOME` but never passed it to the subprocess, so all runs here carried the invoking user's `~/.codex` (`AGENTS.md`, config, plugins) above the prompt — 480 input tokens per task. Fixed, and one arm re-run with it actually private scores **23/40 against 24/40, paired agreement 37/40** with flips both ways, so the leak cost nothing measurable. The per-arm effort flag survived the inherited `model_reasoning_effort = "high"` (astra high reasons more than astra low on 32 of 40 paired tasks). `gpt-5.6-luna` high re-run this way: **12/40** against the API row's 15, agreeing on 33 of 40 tasks with flips only on short behaviours, so the harness residual is inside one-sample noise. `gpt-5.6-terra` high **16/40** (4 memorised): not ahead of luna on v4 where it was 82.5 against 75.0 on v3. `gpt-6-astra` low / medium / high: **24 / 24 / 23 of 40**, 16 / 16 / 15 memorised, **shown-only 100% / 100% / 95%**. Astra returns a running program that fits every shown pair on 38–40 of 40 tasks and 15–16 of those are `1 1 add`-constant coincidences that fail the held-out set: a **40-point** shown-only overstatement against luna's 7.5 (BFS 0.7 on v3), the largest measured. It measures reach, not memorisation per fit: on the 142 full-split tasks BFS 10k fits, astra memorises 17 and BFS 22. The effort curve is flat because astra did not use the knob: median reasoning 256 → 278 → 396 tokens per task (terra 840, luna 2,540), so astra low and high are the same solver here and the row does not say what more thinking would buy. On the sample every arm solves 0 or 1 of 12 tasks past 40 ops; 21–40 ops goes 2–4 / 5 / 7 of 12 for luna / terra / astra. **Phase 2, astra low on the full 1,800-task split: 995/1,800 (55.3%), 714 memorised, shown-only 94.9%, 0 tool attempts.** The sample's 40-op wall was the sample's: astra solves **214 of 840 tasks past 40 ops**, `aligned_maxima` (69) 30/40, `manhattan_point_radii` (94) 25/40, `median_floor` (253) 17/40, with programs far shorter than the witnesses. Memorisation concentrates on flag-valued behaviours (`axis_point_count` 38/40, `farther_choice_from_target` 38), where 8 one-bit held-out pairs are weak evidence and some solves are coincidences. **The authorship question is unanswerable on v4**: hand-written 318/320 against sol-written 677/1,480, but every behaviour past 25 ops is sol-written, so the matched comparison exists only at 1–10 ops (279/280 against 79/80, identical); within the sol-written set solve rate falls monotonically with length. `stack_pbe_world_v1` (human-specified, 102-op median) is the missing cell. BFS 10k, the control, solves only 1–10-op behaviours on either side. | [report](../reports/stack-pbe-v4-codex-exec-20260910/README.md), [codex-exec-frontier-effort-curve (#123)](../../issues/123) |
| **Opus effort curve on `stack_pbe_v4`, via `claude -p`** | Same 40-task seed-17 sample, one untooled sample per task, `claude -p` on the Claude subscription trimmed the way `codex exec` was (every tool off, no settings or MCP servers, an empty directory outside the repo, a two-line system prompt; ~0.6k residual input tokens; **0 tool calls, made or written, in 120 calls**; every call served by `claude-opus-5`). Effort low / high / xhigh: **17 / 20 / 25 of 40 (42.5% / 50.0% / 62.5%)**, 6 / 12 / 13 memorised, shown-only 57.5% / 80% / 95%, 13 / 5 / 1 that do not run. **The knob is spent and the curve rises**, the measurement #123 could not make: median thinking 526 → 1,400 → 1,962 tokens per task (astra 256 → 396), high above low on 38 of 40 paired tasks, xhigh above high on 29; the solve sets are nested (nothing solved at low is lost at xhigh; one `drop_last` flip between low and high). Every gain is a 12–49-op behaviour (21–40 ops: 3 → 5 → 8 of 12); past 40 ops every arm solves 0 or 1 of 12, the 1 being the 49-op fold astra also solves, and what effort does there is turn failures into shown-pair fits that fail held-out (on those twelve: failed 8 → 3 → 1, memorised 4 → 8 → 10; at xhigh 11 of 12 fit, `keep_ascending_pairs` still fails): `median_floor` at 119,941 thinking tokens and 24 minutes is a memorisation. **At xhigh Opus solves the same tasks as astra**: agreement 38/40 with astra high (Opus-only 2, astra-only 0), 37/40 with astra low, at 12.5× astra high's output tokens (281k against 22k for the arm). Two families, one the corpus author's, land on the same 23–25 of 40, so on this sample the difficulty is in the tasks; the authorship split stays confounded with length as in #123. Shown-only overstatement grows with effort, 15 → 30 → 32.5 points (astra 40). Whether Opus reaches astra's 214 long solves on the full split is not measured, and will not be: the owner declined phase 2 on closing #137 (benchmarking frontier models is not this project's goal; do not propose a full-split frontier run unless asked). | [report](../reports/stack-pbe-v4-claude-exec-20260913/README.md), [opus-effort-curve (#137)](../../issues/137) |
| **Size held-out sets by output entropy, and report memorisation per fit beside solve rate** | Shown-pair count is drawn per task (`rng.randint(3, 6)`, always 8 held out), so it is randomised within behaviour. Over astra low's full v4 split, memorised falls **52.6% → 29.6%** and solved rises **44.8% → 64.6%** from 3 to 6 shown pairs; within behaviour, memorisation is lower at 5-6 shown than at 3-4 in **28 behaviours against 4**. More pairs leave fewer wrong programs that fit, and a low-entropy output (a flag) rules out little, so a fixed 8 held-out pairs is weakest where memorisation concentrates. Rule: size held-out sets by output entropy, and report P(memorised given a shown fit) beside solve rate; the aggregate shown-only gap tracks how many tasks a solver reaches (the v3 and v4 frontier rows). | [numbers](RESULTS_DETAILED.md#shown-pair-count-and-memorisation-astra-low-on-the-full-v4-eval-split-123), [codex-exec-frontier-effort-curve (#123)](../../issues/123) |
| **BFS on `stack_pbe_v4`, unpruned** | Same protocol as the v3 BFS row, `mark-28`, `max_depth` 8, budgets are expansions. Full 1,800-task eval split: **80/1800 (4.4%)** at 1,000 nodes, **120/1800 (6.7%)** at 10,000 (v3: 8.9%); 40-task seed-17 sample: **6/40 (15.0%)** at 100,000 (v3: 27.5%). The step function again, wall between 5 and 6 ops: 120/240 at ≤5 ops and **0/1,560 at 6+** on the full split at 10,000. At 1,000 the only solves are the two *first-order* 5-op behaviours; the four 5-op behaviours that open a `[` are 0/40 there and one of them (`reverse`) reaches 40/40 at 10,000 — the open-mark branching of prune-open-mark-states (#70) measured on a corpus. Memorisations grow with budget, 8 → 22, mostly arithmetic coincidences on a 0/1-valued behaviour. The lone 100,000-node solve past 16 ops is a **corpus defect**: `aligned_matches`'s sampler (`stack_pbe.py:370`) stamps a head match and a deterministic `-9` into every example, so a 5-op head-of-list shortcut passes all 8 held-out. One behaviour affected. **Guarded arm** — the same BFS with the #70 predicate (`--guard both`, `remaining` under the depth cap): at 1,000 nodes on the full split and 100,000 on the sample it returns the **identical candidate and verdict on every task** (80/1800 and 6/40), at +1.8% wall clock at 1,000; at 10,000 on the full split 1,798/1,800 are identical with the **same 120 solves**, and the two that differ are extra *memorisations* on `min_pair` (22 → 24) — the smaller frontier reached two more depth-5 coincidences. The pre-registered flip of the four quotation-building 5-op behaviours at 1,000 did not happen. A 6-op program is found when its depth-5 ancestor is popped, and on v4 roots that ball is **1.17M states/task unpruned, 158k guarded (7.39x)** — bigger and less prunable than v3's 981k / 106k — so 100k expansions is 63% of depth 5 even guarded: the null is expected, and the guard's first visible step is bracketed at **~158k to ~1.17M expansions**, unswept. Within the v3 budgets the two arms are the same floor. Identical solve sets and solved programs at all three budgets. | [report](../reports/stack-pbe-v4-baseline-20260901/README.md), [rerun-baselines-v4 (#85)](../../issues/85) |
| **Compute-optimal policy size** | Three arms (90K / 1M / 10M) × two seeds on `deep_corpus_v2`, per-arm LR (2e-3 / 2e-3 / 5e-4), 96 validation tasks, beam 64, depth 8. Per execution the bigger policy searches better at every distance (execution AUC 0.394 / 0.403 / 0.420). The wall-clock winner is set by the device: **10M on the 4090 from distance 4 up** (mean AUC 0.548 / 0.562 / 0.594), **90K on CPU** (0.550 / 0.538 / 0.479), where 10M infers ~5× slower. At a fixed 2e-3 the 10M arm underfit to 90K's level; per-arm LR follows 1/width. 10M overfits after epoch 7 on 1.07M prefixes, so 40M was dropped. In-situ H is headline-grade only at the root for distances ≤ 4 (10M sharpest at d1–3); deeper coverage collapses because beam-visited states are off-path for the bounded oracle (#94). `reports/compute-optimal-20260903/`. | [#80](../../issues/80) |
| **World-authored behaviours get `mark-28` witnesses, and the basis sets their length** | 91 of 95 MBPP / LeetCode-easy behaviours in the int / int-list domain verified on every test, authored in macro form and expanded to `mark-28`. Nothing failed for want of an op: the misses are one non-function and three fuel exhaustions. The expanded witnesses are **longer than v4's** (median 102 ops against 43) while their macro form is a median 17 tokens, so the length is the basis's, not the source's; the macro library the authors wrote is a highways (#96) library written top-down **for world programs only**: [macro-compression-check (#144)](../../issues/144) later measured it against v4 and found 35 of its 133 macros ever occur in a v4 witness, all stack plumbing, compressing v4 by a third against world-v3's four fifths. Two machine limits v4 never touched: `MAX_QUOTATION_DEPTH = 32` caps a self-applying loop at ~7 iterations, and 100,000 fuel caps enumeration near 10^3–10^4 numbers. Test-defined witnesses inherit the reference as the behaviour (six solves replay reference quirks). No public corpus ships concatenative programs with I/O; the in-domain public pool is ~2,600 human-written behaviours with tests. **Yield on the wider pool** (waves 1–5 of #127, 500 behaviours, Codex authors): MBPP 234/236, CodeARC 229/234, LeetCode-medium 21/25, LeetCode-hard 2/5; every miss but two is fuel (the two are CPython set order). LeetCode is exhausted at 40 medium/hard in-domain problems; about 96 MBPP and 31 CodeARC behaviours remain that pass the sampler. Authoring costs 3–4k tokens and 2–4 minutes of agent time per behaviour (1.7M tokens for the 500); the library grew 16, 7, 8, 4, 4 macros per 100 behaviours (94 → 133), and wave 1 exposed a depth-capped canonical `gcd`. Overlap with v4 rises as the pool thins (9 and 7 exact witness matches in waves 4–5, scalar one-liners). | [probe report](../reports/world-behaviours-probe-20260909/README.md), [wave-1 report](../reports/world-authoring-20260910/README.md), [ledger](RESULTS_DETAILED.md), [training-data-sources (#118)](../../issues/118), [world-authoring-500 (#127)](../../issues/127) |
| **Compute-optimal policy size on `mark-28`** | The #80 question on `stack_pbe_v4`: arms 1m / 2m / 10m (655,836 / 2,045,660 / 6,288,412 params), two seeds (the protocol asks three; #80 also ran two), CPU and CUDA cells, 300 eval tasks in witness-length buckets, beam 64 × depth 48 with the #70 guard. **The size axis is flat**: solve rate 0.61 / 0.59 / 0.62 at 1–5 ops, 0.27 / 0.27 / 0.23 at 11–20, 0 at 21–40, and per execution the three arms are within 0.01 AUC (hits replayed under a corrected counter after review); on wall-clock 1m wins on CPU (10m −0.04 paired at 1–5) and ties on CUDA. Cost-to-clear pair on the cohort: coverage 0.18 for every arm, total 1,009 / 1,374 / 2,198 s CPU and 887 / 940 / 1,074 s CUDA. Cause: v4's 313,560 rows are 175 programs on fresh inputs, so cloning peaks at epoch 1–2 (val CE 0.925–0.976) and overfits from epoch 3 (1m: train 0.10, val 1.99 by epoch 12); the per-arm LR is ∝ 1/width and ~16× below `wl-core-v1`'s. What the beam does find: 11 of 43 behaviours and programs shorter than the witness (depth 2 for 4-op, 11 for 12-op). The two long solves the report quotes — **44-op for the 92-op `bounds_cover_list_flag` witness, 28-op for the 18-op `all_positive`** — are **held-out-surviving shortcuts, not the behaviour** (see Superseded, 2026-09-09): the first tests only the list head, the second returns the minimum. At these epoch 1–2 checkpoints the longest verified solve is the 10m seed-1 arm's 22-op `capped_sum` (20-op witness), verified by the 10,000-draw check of [world-plus-v4-policy (#134)](../../issues/134); the 1m arm searched at epochs 3–6 verifies 31- and 40-op catalogue witnesses (see Superseded). On the #85 seed-17 sample: **6–10/40** against luna 15, BFS-100k 6, qwen 6. | [report](../reports/compute-optimal-mark28-20260903/README.md), [compute-optimal-mark-28 (#101)](../../issues/101) |
| **World-authored training data under the #101 recipe** | The 1m next-op policy trained on `stack_pbe_v4` train alone and with `stack_pbe_world_v3` train added (world behaviours whose program or skeleton equals a v4 eval witness dropped, model selection pinned to the same v4 holdout), seeds 0 / 1 / 2, searched at every epoch 1–6 on #101's 300-task cohort, solves verified at 10,000 draws per mode. **Holdout CE improves on every seed** (0.9541 → 0.8576), but a stack-blind op 4-gram gains about as much from world programs (1.280 → 1.192). **The search gain is one behaviour whose witness world programs contain**: `keep_below`, whose 6-op witness sits inside 156 world fit programs and no v4 fit program, is never solved by v4 only **at beam 64** (solved-program-cache (#151) finds it from v4 alone at beam 512, so this is a statement about the budget, not about what the policy can represent) and is solved with that exact witness by v4 + world; the rest of the cohort nets slightly negative, but 29 of its 43 behaviours are never solved by either arm, so it cannot show transfer to them. **Validation-CE selection understates search for v4 only**: its verified solves peak at epochs 3–5, after its CE minimum at 1–2, and there it verifies the same 31- and 40-op catalogue witnesses as v4 + world. **Dropping the 156 world programs that contain that witness removes the search gain and keeps the loss gain** (keep-below-ablation, #136): `keep_below` falls from 186 to 7 solves over 18 cells, the other 42 behaviours stay level with v4 only (1,301 / 1,256 / 1,281 over v4 only / v4 + world / ablated), and holdout CE is 0.8710 ± 0.0050 against 0.8576 and 0.9541; dropping 156 world programs at random (one seed) costs more CE (0.9135) for fewer rows. The drop arms verify a 46-op `bounds_cover_list_flag` program against a 92-op witness, the longest verified solve for any `mark-28` policy. Per-epoch numbers are in `RESULTS_DETAILED.md`. | [report](../reports/world-plus-v4-policy-20260912/README.md), [world-plus-v4-policy (#134)](../../issues/134); [ablation report](../reports/keep-below-ablation-20260913/README.md), [keep-below-ablation (#136)](../../issues/136) |
| **`aligned_matches` examples all share one alignment** | Its sampler `_partly_matching_lists` stamps `right[0] = left[0]` and `right[1]` = the first `SMALL` value differing from `left[1]` into every draw. Over 100,000 draws: index 0 always matches, index 1 never does, `right[1] == -9` in 94.8%, and the reference output is exactly `[left[0]]` in 90.2%. A program that emits `left[0]` and stops passes about 90% of held-out examples without a comparison, and the #134 / #136 policies found exactly that: all three distinct `aligned_matches` programs they graded as solved (26, 28 and 32 ops) are verified shortcuts, two of them the head of one list wrapped in a quotation, failing 983 of 10,000 sampler draws, the draws where the reference has a second match. Not fixed: a sampler edit changes every v4 `aligned_matches` task and every published v4 number was measured on the current payload, so the fix is a corpus version. Pinned by a strict xfail in `tests/test_stack_pbe.py`; `catalogue_source_digest` now records sampler and reference source in new manifests so the next such edit is visible. | [aligned-matches-sampler (#141)](../../issues/141), [verify-solves-hardening (#142)](../../issues/142) |
| **Stack witnesses are written, then run** | On `stack_pbe_v4`, 84% of witness ops (so of next-op training rows) are taken under an open mark, where the step only edits program text and the input does not move. 127 of 220 witnesses execute a quotation exactly once (mean 1.57), 60% of executions fall in the last tenth of the program, the largest execution's quotations are a median 60% of the witness, and 57% of fuel is spent inside combinators where no trajectory state exists. It sharpens with length (41+ ops: 85% writes, one execution). `stack_pbe_world_v3` is more cyclic because each macro call expands to its own write-run cycle (mean 3.63 executions, spread evenly), but 176 of 526 are still >=80% writes with <=2 executions. Consequence: the prefix-policy's Markov framing is mostly next-token prediction of program text, and sub-goal relabelling has a median 5 closed states per witness to name (no open mark and no parked quotation; 14.0% of ops), of which 1.57 follow an execution; the rest are direct ops around the single run. Whether staged witnesses learn or search better is **not measured**. | [report](../reports/witness-trajectory-shape-20260919/README.md), [witness-trajectory-shape (#150)](../../issues/150) |
| **Search width buys coverage on `stack_pbe_v4`** | The #101 300-task cohort (43 behaviours), depth 48, `witness-s0-e4`, one host. Widening the beam 8x (64 -> 512, three doublings), **cache held constant**, takes verified behaviours 12 -> 16 and lost none *in those cells*: `bounds_cover_list_flag`, `farther_choice_from_target`, `keep_below` and `sum_negative` are added. Like-for-like on the clock that is 162 s -> 965 s with the cache (6.0x) or 195 s -> 1369 s without (7.0x). Coverage is lexicographically first in `docs/metrics.md`, so this is a gain in the metric at 6-7x the cost, and beam 512 was still climbing. **This voids my own earlier claim that width was exhausted** (see Superseded). "Lost none" is an observation about these four cells and this checkpoint, not a property of width: on the staged checkpoint of best-system-command (#158) the same ladder loses `all_positive`: library-off between beam 256 and 512 (18 -> 17), library-on between 128 and 256, where the count stays at 16 only because `pair_floor_averages` replaces it. `keep_below`, which keep-below-ablation (#136) found only when 156 world programs containing its exact witness were in training, is solved from v4 alone at beam 512 — one behaviour in one cell, so read it as "#136's result is a beam-64 result" rather than as a general substitution of search for data. Numbers in `RESULTS_DETAILED.md`. | [solved-program-cache (#151)](../../issues/151), [clear-stack-pbe-v4 (#99)](../../issues/99) |
| **Training on world data is worth 5-6x on deficit, saturates, and moves no coverage** | A clean v4 + **full** world-v3 arm (#101's 1m recipe, three seeds, 429,078 fit rows over 786 behaviours, validation pinned to the v4 holdout) reaches a median **0.66 nats** per step along world-v3's eval witnesses, against 3.29-4.19 for v4-only policies and 0.76-1.10 for the #136 arms that dropped 159 world behaviours. So seeing world data is worth 5-6x -- and it **saturates**: those last 159 behaviours are worth 13%, and deficit is flat across six epochs while top-1 share rises 0.645 to 0.745. **Coverage does not move at all**: 0 and 1 of 44 at epochs 1 and 3 against BEST's 1 of 44, a 6.3x deficit reduction for nothing. The remaining gap is 23.9x, and the untouched term is program length: at the macro form's 28.5 tokens the composed figure is 4.5x over rather than 150x, which is arithmetic on today's numbers and not a forecast. | [clear-world-v3 (#161)](../../issues/161), [macro-compression-check (#144)](../../issues/144), [training-data-sources (#118)](../../issues/118) |
| **On world data the system solves 1 of 44, and depth is not the lever** | `goals/g1.md` names the objective as cost to clear on v4 **and world data**; the world half had never been measured. The pinned system (`staged-s0-e3`, beam 64 x depth 48, library on) on `stack_pbe_world_v3`'s 44 eval tasks: **1 solved, coverage 0.023, 71.1 s, 0 memorised**, and `max_depth` on 43 of 44. The witnesses run 8 to 827 ops, median 150, and only **4 of 44** are within depth 48, so the search ran out of program rather than of beam -- which puts width (#158) and size (#159) out of play here. **Depth is not the lever either**: at depth 48 / 96 / 192 / 384 the system solves 1 / 1 / 1 / 1, for 69.7 / 196.9 / 641.7 / 1,787.8 s -- 8x the depth is 25.6x the clock and zero extra solves. Measured per-step deficit along the eval witnesses themselves (`experiments/witness_deficit.py`): **4.19 nats on world-v3 and 1.84 on v4**, against an `ln 64` budget of 0.028 and 0.104 per step at their median lengths -- 150.7x and 17.7x over, with a median survival depth of **2 steps** on both. So the policy is nowhere near these programs, and **shortening L does not close it**: at the macro form's 28.5 tokens the budget is 0.146 against a measured 4.19. But the deficit is measured along *authored witnesses*, and the same system solves 180 of 300 v4 tasks while only 5 of 45 v4 eval witnesses are within budget, so the search finds other programs and this diagnostic cannot decide a behaviour either way. **What it can do is discriminate where coverage cannot**: five 1m checkpoints at the same recipe run 4.19 / 3.79 / 3.29 nats when trained on v4 alone and **1.10 / 0.76 when trained on v4 + world-v3**, with top-1 share going 0.33 to 0.70 -- a fivefold effect on a split where every one of them still solves 1 of 44. Witness length is an upper bound, so this does not prove no short program exists; it proves the published protocol cannot clear the split. Zero memorised means graded and verified coincide on this split, unlike v4's. | [clear-world-v3 (#161)](../../issues/161), [best-system-command (#158)](../../issues/158), [macro-compression-check (#144)](../../issues/144) |
| **Macros as actions move world coverage from 0-1 to 3-4 of 44, and one macro choice costs the beam's whole budget** | The #161 world arm retrained with the 133 authoring macros as actions beside the 28 ops (161 actions). A macro chosen under an open mark writes its expansion into the body and at top level runs it, so no state holds a macro name and run-body-ops-table (#149) was not needed. Three seeds at matched updates, `BEST`'s beam over the 161 actions, held-out graded: **4 of 43, 3 of 44 and 4 of 44** against 1, 1 and 0 for the 28-op baseline through the same loop. That is the registered MOVES (4 or more in two of three seeds) and the first cells on this split above 1; every solve is 12 actions or fewer. **The budget law still binds**: witnesses shrink from a median 149.5 to 28.5 actions and accumulated deficit halves (107-125 to 56-59 nats) because per-step deficit triples (0.66-0.78 to 2.08-2.38), so the arm is 13.5-14.3x over `ln 64` where #161's arithmetic said 4.5x. Not registered, two seeds: a macro step costs **4.0-4.25 nats** and is the policy's top choice 2-4% of the time, against 1.65-1.75 and 43-44% for a base-op step, and training frequency helps slowly (7.8-8.0 nats for a macro in under 5 fit tasks, 3.7-3.9 in 80 or more). A cell is charged 262-293x the baseline's fuel and takes 35-73x its summed search time. Seed 0's 44th search (`codearc-26`) does not terminate: one `fold` that squares its accumulator doubles an integer's size per iteration on 837 fuel, a second route to stack-machine-quotation-growth (#172) that neither the state cap nor a deadline catches; the task is recorded as not run. Caveats: 44 tasks and the same three or four in every seed; a 5,000-fuel cap on one top-level macro application that the baseline lacks; the macro library shares an author with the eval set. | [macro-action-space (#162)](../../issues/162), [clear-world-v3 (#161)](../../issues/161), [stack-machine-quotation-growth (#172)](../../issues/172) |
| **World-v3 has a dev split, and the pinned recipe solves 11 of its 258 tasks on every seed** | Half of world-v3 train (258 behaviours, 264 left as fit) is held out as a set agents may tune on (owner, 2026-12-06), ids in `dev_split_v1.json` beside the corpus manifest; behaviours sharing a program or skeleton stay on one side, and 26 whose shape is in v4 train or the staged witnesses stay in fit. Policies that never saw world data, through `solve` (beam 64 x depth 48, library on): `BEST` and the same recipe at seeds 1 and 2 solve **11 / 11 / 11**, 9 of the 43 tasks with a witness of 20 ops or fewer, 2 of the 54 at 21-100 and **0 of the 161 over 100**. The solved sets differ by 1-2 tasks each way (union 14): seeds agree on the count and disagree on the tasks, so a change is judged against the same seed, task by task. The novelty-reduction (#171) policy, trained on its own goals only, solves **6** at the loop's start and **9** three cycles later (control branch, seed 0), every one with a witness of 8 ops or fewer: the first realistic-task reading of that loop, one seed and unregistered. Held-out graded, not draw-tested; clocks contended, so no cost is claimed. No policy has been trained on fit alone, so no world-trained arm has a dev number; training rows chosen through `compute_optimal_mark28.split_tasks` now leave dev out unless `WL_FULL_WORLD_TRAIN=1`. 11 dev witnesses are a single macro (7 over 100 ops): score them separately for a system that searches macros (landed as carved, owner, 2026-12-06). | [report](../reports/world-dev-split-20261206/README.md), [world-dev-split (#206)](../../issues/206), [novelty-reduction (#171)](../../issues/171) |
| **Tracing a library's own tests gives single calls, not programs; real solutions are 7 applications in a Python basis** | Three probes for trace-library-data (#204), run by subagents and regenerated from their saved output. Tracing the tests and doctests of toolz, more-itertools and funcy records 36,491 calls to public functions in which a result flows through three calls in a row **once** (`iterate -> extract -> take`; 5 distinct connected groups of three or more calls, which also count one result with two consumers); the multi-step structure is inside the libraries (23 distinct internal call trees in more-itertools), which is a macro library, not a corpus. It does give per-function examples: 101 of more-itertools' 161 functions have int-only calls. The more-itertools counts are for recorded calls; five tests ran past a 3,000-call cap. Counting each builtin, stdlib call, operator, loop and `if` as one application, the median world-v3 reference solution is **7 applications**, against 20 tokens in macro form and 136 `mark-28` ops; operators and subscripts are 55% of the applications and 30 callables cover 90% of the named calls. Volume exists without tracing: KodCode-V1 (487,432 problems with solution and tests, CC-BY-NC) and CodeI/O (about 455K functions with generated inputs). Not measured: downstream code that uses these libraries, and how long the traced functions are in `mark-28`. The owner's purpose for this data is intermediate-length realistic samples (2026-12-06): world-v3 train has 111 of 522 tasks at 20-100 `mark-28` ops, v4 train 4,440 of 7,000. | [trace-library-data (#204)](../../issues/204), [training-data-sources (#118)](../../issues/118) |
| **Values traced out of reference solutions give a 600-task dev set graded by Python steps; the pinned recipe solves 89** | `stack_pbe_traced_v1` (private Hub dataset, manifest in `wandering_light/evals/data/stack_pbe_traced_v1/`): each task is a reference solution's arguments and one value it computes on the way to its answer, with the Python expression that reproduces it. 600 dev tasks, 100 in each of six bands of Python steps, a locked 300-task test split (50 per band, carved December 8; never tune or train on it) and 2,344 training tasks sharing no solution (or copy of one) with dev or test and no task with world-v3 dev (revision `255ab024`; the first, `50a239f4`, had 2,867 training tasks and no test), from MBPP, CodeARC, LeetCode, CodeI/O and KodCode. `BEST` solves **39 / 25 / 12 / 8 / 4 / 1 per 100** from 0-1 steps to 9+. No witnesses, so `mark-28` length is unmeasured and solves are held-out graded only; its training split was first trained on by traced-search-then-train (next row). CC BY-NC 4.0 as a whole (KodCode). | [record](../hypotheses/traced-library-data.md), [report](../reports/traced-values-20261207/README.md), [traced-values-dev-set (#207)](../../issues/207) |
| **Training on the programs search finds on traced training tasks lifts traced dev from 14.1% to 18.8%, and a second round adds more (19.3% against 17.3%)** | BEST's search verified 476 of 2,867 `stack_pbe_traced_v1` training tasks (16.6%). Retraining BEST's recipe from scratch with them added, at matched rows and updates, solves 109/118/111 of 600 traced dev tasks against the retrained control's 90/83/80 (seeds 0–2): mean net +28.3 against a registered bar of 10, ahead in every seed pair. 80% of the gain is in the three shortest step bands, and 5–7% of gained tasks reuse a harvested program verbatim. Seeding BEST's library with the same programs, without retraining, gains 10 over BEST's 89, all verbatim. On world-v3 dev it solves 14/12/13 of 258 against the control's 11/12/12: no dilution, no clear gain. Round two (the retrained policy searches the training split again, labels joined to the new 2,344-task split) solves 118/113/117 against round one retrained on the same split's 108/103/100: net +12.3 against the bar of 10, ahead in every seed pair; the owner stopped the loop there. For scale: BEST with an 8× wider beam (b512) solves 20.7% at 7.2× the search executions ([ladders](../hypotheses/settled-ladders-on-graded-dev.md)), so training gets about two thirds of that gain at no extra search. | [record](../hypotheses/traced-search-then-train.md) |
| **Retraining BEST's recipe on a strong search's traced witnesses lifts traced dev to 23.3%, ahead of its own harvest's 19.3%** | The Codex native search (branch `codex/traced-stack-dsl`) left a verified base-op witness for 1,911 of the 2,344 clean `stack_pbe_traced_v1` training tasks. All 1,911 pass the grader on held-out examples, and 574 are longer than BEST's depth of 48. Retraining BEST's recipe from scratch on the 1,337 within depth, at matched rows and updates (token gap −2.5%), lets BEST's unchanged beam solve 138 / 141 / 140 of 600 traced dev tasks (seeds 0–2). That is against the control's 90 / 83 / 80, round one clean's 366 own-search labels (108 / 103 / 100) and round two's 501 (118 / 113 / 117). Mean net is +55.3, +36.0 and +23.7 respectively, against a registered bar of 10, ahead in every seed pair, at 0.81–0.88× BEST's search executions. 44% of the gain over round two is in bands 3 and above. Per label it yields less than the own harvest (0.041 against 0.053–0.063 dev tasks), and the arm had 2.7× the labels. So the larger witness set teaches more; whether a stronger search's label is worth more one for one is not settled. For scale: b512 20.7% at 7.2× the executions, and BEST's beam with the library words 17.8%. | [record](../hypotheses/traced-expert-witness-training.md) |
| **Given the same 133 authoring words, `BEST`'s beam solves 17.8% of traced dev; a C++ search with no model solves 30.8% in a twentieth of the time** | The control for a Codex auto-research run that reached 59.0% of the 600 traced dev tasks in 778 s (branch `codex/traced-stack-dsl`, `0302e3a`, unpushed; `BEST` 14.8% in 1,272 s in the same window) by searching the 28 ops plus the 133 words of `macros.txt` in a C++ interpreter. The owner ruled (2026-12-08) that searching those words counts, given a control with the same words. The macro-action policy of macro-action-space (#162) through `BEST`'s beam, 16 s a task on eight workers: 107 of 600 in 1,007 s, one seed, stopped by the cap on 456 tasks at a median depth of 4 actions. That branch's search with no model solves 14.8% on the 28 ops in 62 s and 30.8% with the words in 47 s (regraded here). So the Codex gain is vocabulary plus a fast engine; the [fragment experiment](../hypotheses/traced-fragment-search.md) subsequently paired a fast engine with a trained policy. The control's policy saw world-v3 train, which favours it; 59.0% is in-sample and test is unread. A Claude review of the Codex branch (2026-12-13, [report](../reports/traced-stack-dsl-review-20261213/README.md)) found that 59.0% is the best of 16 configurations scored on dev (56.2% to 59.0%) and that the 30.8% run's code is in no commit; it found no leakage. | [record](../hypotheses/policy-beam-with-library-words.md) |
| **Learning from verified stack searches adds 7.0–8.7 points on traced dev at 20 ms per task** | The first pair improves from 50.3% to 57.5%, including inference. It gains 6.3 points beyond complete training program replay. KodCode training transfers to CodeI/O and handwritten tasks. No consistent world-v3 transfer. At 10k the policy beats a more expensive 15k fixed control by 5.8 points. Charging training to a single batch removes the advantage. At 50k attempts the gain of 3.2 points misses the predicted 4. With list decomposition at 1M, fixed costs score 65.3% vs 66.5% learned, an inconclusive difference. The test set stays locked. | [record](../hypotheses/traced-fragment-search.md) · [commands](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs) |
| **Refitting learned prices on reusable functions helps excluded training folds, with an inconclusive dev result** | At 20 ms the grouped training check rises from 65.66% to 66.93%. On dev the first comparison moves from 57.83% to 57.67%. At 10k attempts dev rises from 59.83% to 60.33% with 1.92% less CPU. Both dev intervals include zero. | [Record](../hypotheses/traced-open-search.md#learned-functions-on-traced-dev) · [Figure](../reports/traced-open-search-20261220/library.png) |
| **Filtering learned from wasted work is optional** | It saves 23.91% of solver CPU at 50k but drops 65.00% to 64.33%, missing the half-point tolerance. At 100k both reach 65.83%. [Costs and limits](../hypotheses/traced-expression-grammar.md#dev-test-with-a-frozen-filter) | |
| **Learning pays for itself on one pass of traced dev at long budgets** | At 1M, the earlier price learner reaches 66.50%, learning functions 69.00% with 2.63% less total CPU and 2.34% less elapsed time. The corrected model reaches 69.50% vs 66.00% for fixed search given 2.5M to cover both costs, saving 19.58% CPU and 7.84% elapsed. Against the earlier learner given 1.5M it gains 3.00 points while saving 11.98% CPU and 8.21% elapsed. | [Figure](../reports/traced-open-search-20261220/cold.png) · [Record](../hypotheses/traced-counterexample-teacher.md#training-and-one-dev-pass) |
| **New functions have to remain callable for the measured gain** | Leaving all other prices unchanged, enabling learned functions raises traced dev from 63.50% to 69.00% at 1M, with 13.10% less solver CPU. Excluding whole-answer replay, the gain is +4.72 points [2.22, 7.47]. The earlier model trained without new functions scored 66.50%. | [Example](../reports/traced-open-search-20261220/access.png) · [Intervention](../hypotheses/traced-open-search.md#the-contribution-of-executing-learned-functions) |
| **Backward search can be learned without seeing requests** | On excluded training groups at 50k the solver learns on its own machine, reaching 63.52% vs 57.72% for equal-price forward search at 200k with 18.85% less CPU and 16.14% less elapsed including discovery. Manual prices and joins are stronger at 67.17%. | [Evidence](../hypotheses/traced-learning-without-requests.md) · [Figure](../reports/learning-value-20261221/before-tasks.png) |
| **Learned backward search transfers to traced dev** | With training and deployment paid, ungraded learning reaches 67.17% vs 64.17% for longer forward search. The corrected student reaches 69.33% vs 65.67% forward. Both use less CPU and elapsed. Handwritten joins remain competitive. | [Record](../hypotheses/traced-learning-without-requests.md#frozen-dev-transfer-with-training-charged-2026-12-25-pacific) · [Figure](../reports/learning-value-20261221/backward-dev.png) |
| **The solver can learn how to search backward** | On held-out traced training groups, the learner reaches 75.60% vs 73.45% for longer forward search with 27.10% less CPU and 7.70% less elapsed, including discovery before inner caching. Handwritten joins remain competitive. | [Record](../hypotheses/traced-synthesizing-inverses.md#does-the-learner-need-the-extra-inverse-operations) · [Figure](../reports/learning-value-20261221/inverse-scope.png) |
| **Learning functions pays even with caching for every solver** | On traced dev, learning operation prices solves 66.50% with 1.25M attempts and learning executable functions too solves 69.00% at 1M, saving 9.00% CPU and 4.04% elapsed with training included. At equal cap the cache makes the price learner cheaper. Challenging training mistakes gives 69.50% with uncertain gain over functions. | [Figure](../reports/learning-value-20261221/full-cost.png) · [Record](../hypotheses/traced-selective-reuse.md#learning-with-a-common-cache-training-included) |
| **Reuse within search saves 23.19% of job CPU on traced dev** | At 50k attempts caching map, filter and fold calls preserves every answer and solves 65.00%. With both systems cached, the learned solver at 20 ms gets 60.69% vs fixed prices at 40 ms on 55.39%, saving 12.57% of CPU and 10.01% elapsed before training. | [Figure](../reports/learning-value-20261221/short-dev.png) · [Record](../hypotheses/traced-selective-reuse.md#deployment-on-traced-dev) |
| **A frozen solver reaches 69.50% on traced dev** | The earlier learner scores 66.50% at 1M attempts. Using learned functions, delayed execution and corrections during training adds 3.00 points [0.84, 5.26] and uses 25.80% fewer VM executions. The policy before corrections already reaches 69.00%. Repeating with the 1.5 s deadline and the same fast engine gives 66.17% → 68.11% with learned functions and 68.28% with corrections. Excludes training. | [Figure](../reports/traced-open-search-20261220/large.png) · [Record](../hypotheses/traced-counterexample-teacher.md#repeating-the-deadline-comparison) · [Run](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs) |
| **Learning to reverse a computation helps on typed lists** | Observed cycles give guesses for working backward from a new target. Forward checks, guesses, fitting and replay are charged. At 1024 calls, 44.95% → 51.40% with 9.11% less job CPU. Starting over with every target changed gives 44.13% → 50.78% at 10.02% less CPU. Even shuffling the learned partners within types costs over four points. This is a discovery-stream result on `wl-core-v1`. | [Record](../hypotheses/learning-to-undo-search.md#replaying-at-the-meeting-point) |
| **The same online update works on typed function chains** | Starting from scratch at 1024 calls, the solver improves 42.02% → 44.95% over type-aware search given 25% more calls. Changing every goal and restarting gives 41.54% → 44.13%. Both save CPU and elapsed, including learning. Counting alone reaches 44.06% and 42.70%. The additional value of conditioning is uncertain at covered cost. | [Figure](../reports/traced-open-search-20261220/portable.png) · [Record](../hypotheses/search-learning-across-machines.md#a-common-estimator-on-both-machines) |
| **Numeric identities are optional for many of the online gains** | With 0.319 MiB of statistics, an ungraded learner using shape and equality raises 62.93% to 69.35% from equal starting prices. Counting with extra search reaches 66.57%. On frozen dev at 20 ms it reaches 54.33%, behind standard features at 56.31%. | [Figure](../reports/traced-open-search-20261220/relations.png) · [Record](../hypotheses/traced-relational-transfer.md#learning-from-anonymous-relations-on-first-encounters) |
| **A solver can grow a vocabulary from its own answers without an archive** | From equal prices with shape and equality features, adding a bounded library improves the online learner from 70.11% to 71.20% with 2.97% less total CPU. Fixed given prices at twice the attempt cap score 69.80%. The last active snapshot gives an uncertain gain on dev. Updating on all ungraded submissions with standard features reaches 68.11% vs 66.67% for prices alone with 25% more attempts, using 10.24% less total CPU. [Costs](../hypotheses/streaming-function-discovery.md#functions-against-a-more-expensive-price-learner) | [Figure](../reports/traced-open-search-20261220/growth.png) · [Record](../hypotheses/streaming-function-discovery.md#changing-the-action-set-during-learning) |
| **Novel inputs can still benefit from memory** | Keeping the bounded learner raises 69.30% to 73.49% on random training blocks. After changing the number of inputs, keeping memory raises 70.37% to 71.94% and saves 5.55% CPU, even though the incoming examples trigger a proposed reset. Moving from non-list goals into the list block instead loses 1.84 points. | [Figure](../reports/traced-open-search-20261220/retention.png) · [Record](../hypotheses/traced-stream-learning.md#transfer-depends-on-direction) |
| **Learning early helps when the solver starts without price preferences** | With equal starting costs an online learner that updates when the number of source groups doubles improves 69.57% to 70.73%, using 3.13% less total CPU. With the given starting table it keeps accuracy but costs more. | [Figure](../reports/traced-open-search-20261220/doubling.png) · [Record](../hypotheses/traced-stream-statistics.md#earlier-updates-help-from-an-equal-start) |
| **Learning while a request waits pays on an ungraded training queue** | With time for delayed answers, [retaining evaluations](../hypotheses/traced-unfinished-requests.md#public-retry-reproduces-the-decisions-and-pays-its-way) and retrying after learning from other questions gives 71.32% vs 69.85% from one pass at 25k, with 14.90% less CPU and 5.40% less elapsed. [Reviewing submissions](../hypotheses/traced-agreement-across-searches.md#the-learner-can-also-correct-its-own-earlier-answers) reaches 72.19%, fewer errors than a covering 30k pass. Peak memory grows with pending requests. [Guide](GUIDE.md#resume-the-traced-learning-experiments) |
| **A small online learner can start from equal prices** | On first encounters, learning from ungraded submissions lifts 62.93% to 69.57% with 27.54% less total CPU. The learner retains 0.613 MiB of numerical statistics. The halfway model gets 56.44% on 20 ms dev vs 50.50% for the standard fixed table. The existing starting costs help, with 71.26% for the same update vs 69.80% for twice as many fixed attempts. [Results](../hypotheses/traced-stream-statistics.md#what-the-initial-prices-buy) | |
| **Learning from first submissions transfers to traced dev** | At 20 ms, a final fit on the solver’s own ungraded answers moves 50.28% to 59.37% across training orders. Excluding whole-answer replay, the gain ranges from 7.71 to 9.32 points. The seed 0 result survives removal of training grades and reference programs. Separately, learning from counterexamples in training moves the same library from 57.78% to 59.44%. Both comparisons use frozen policies and exclude training costs. | [Figure](../reports/traced-open-search-20261220/dev.png) · [Ungraded](../hypotheses/traced-stream-learning.md#the-cost-of-not-seeing-grades) · [Corrected](../hypotheses/traced-counterexample-teacher.md#correcting-a-training-fit-helps-at-20-ms-on-dev) |
| **A solver can learn while it works on traced training problems** | From scratch, learning from its own first submissions without grades reaches 71.65% at 50k attempts vs 68.44% fixed at 75k. With all setup, search, learning and grading charged, it also beats 69.80% fixed at 100k, using 23.56% less CPU and 10.48% less elapsed time. This is a first-encounter score on the training stream, excluding tune. | [Record](../hypotheses/traced-stream-learning.md#learning-on-first-encounters-across-shuffles) · [Figure](../reports/traced-open-search-20261220/stream.png) · [Run it](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs) |
| **Delayed execution recovers 30% of solver CPU on traced dev** | Checking a short example first and completing fragments on demand preserves all programs at 10k, 15k and 50k attempts. Spending the savings on 75k attempts with learned functions improves 62.67% to 64.83% vs the earlier 50k policy, with 6.7% lower median solve CPU. At 20 ms, 50.67% fixed rises to 58.50% learned with functions. The incremental gain over the previous learner at 20 ms is inconclusive. Training is separate. | [Record](../hypotheses/traced-open-search.md#delaying-execution-on-traced-dev) · [Figure](../reports/traced-open-search-20261220/delayed.png) · [Run it](GUIDE.md#solve-traced-tasks-with-learned-stack-fragment-costs) |
| **Learning functions and selecting examples saves 32% of solve CPU at 10k attempts** | Traced dev goes from 59.83% to 59.50%. At 12.5k the combination reaches 60.00% with 17.93% less CPU than the original 10k. The accuracy intervals include zero. Selector training consumes much more CPU than one pass saves. | [Record](../hypotheses/traced-open-search.md#selection-on-traced-dev) · [Figure](../reports/traced-open-search-20261220/selector.png) |
| **Handed the true intermediate values and loop bodies of the reference solution, the search solves 23.6% of traced tasks at 6–8 Python steps against 9.1% directly; three in four still fail** | An oracle ceiling for subgoal prediction, on the 825 training tasks of 4 or more Python steps (dev and test unread). The solver is the Codex branch's one-routine search with no learned parts at a fixed work budget, and a decomposition counts only when it composes into one mark-28 program that passes the grader. Closed traced values alone give 15.5% at 6–8 steps and 42.1% at 4–5 (23.8% directly), where four times the search work without them adds 1 point. Adding each comprehension's body as its own sub-task gives 23.6% and 49.3%; that increment was registered as undecided (between 5 and 15 points). The remaining failures are bodies that index a captured list, loop iterables such as ranges and sets, and stages that fit their examples but fail held-out: Python-shaped subgoals are long in mark-28. About a third of the subgoals are functions, not values, and half of those read a variable from outside the loop. The 9+ band has 9 training tasks (1 solved). Lambdas, set and dict comprehensions and fold steps were not attempted. | [record](../hypotheses/oracle-waypoints.md) |
| **Words the search mines from its own training solutions add 7 to 8 points on traced dev; against the 133 authored macros at equal search work the comparison is inconclusive, with the authored macros 1.3 and 2.5 points ahead** | One C++ beam, one seed. The search solves traced train with the 28 ops, the fragments of its solutions that save the most ops become words, and it repeats; it stopped after three rounds, when the gain on a held-out train slice fell under one point. At 250k and 1M attempts a task, the 64 learned words take dev from 19.2% to 27.7% and from 22.0% to 29.5%. The authored macros reach 29.0% and 32.0%: a lead of 8 and 15 tasks that a paired sign test does not separate from noise (p = 0.54 and 0.23), at about seven times the wall clock. Every setting was chosen on train and every dev program was regraded with the unmodified grader. Long tasks do not move: 2 of 100 at 9+ Python steps in every arm. On the training slice the two libraries differ by kind of concept, not by length: 47 of the 51 tasks only the authored arm solves need control flow (`ifte`, `filter`, a comparison), which the 28-op search never produces, so the mining rule never sees it. Dropping words the search does not use has little room: 62 of the 64 pass the registered rule on the 2,053 tasks they were mined from. The code is in `experiments/learned_words/`. | [record](../hypotheses/learned-library-words.md) |
| **Policy size is flat at a fixed epoch, not only at a CE-selected one** | The staged rows of staged-witness-reauthoring (#155) trained at 1m / 2m / 10m, three seeds, six epochs, epoch 3 **pre-registered** as the comparison; cohort search at beam 64, library off. Verified behaviours of 43: **15.67 / 16.00 / 16.33** at epoch 3, so **9.6x the parameters buys under one behaviour** -- and pooled over all 12 cells per size the arms are 15.58 +- 0.64 / 16.17 +- 0.69 / 16.17 +- 0.90, so 2m and 10m are identical and the gap is **smaller than the seed spread** (median 1 behaviour within one size and epoch). **On the objective the larger policy is worse**: it expands fewer nodes (1,744 / 1,703 / 1,669) at 1.19 / 2.20 / 4.69 ms per expansion, so ~3.9x the clock for the same search, and `docs/metrics.md` compares coverage first, then cost. Validation CE over the same arms falls 2.676 -> 2.247, so 0.43 nats buys 0.67 behaviours -- epoch-selection-in-behaviours (#154)'s finding restated on the size axis. What size buys sits past 20 ops; the 1-5, 6-10 and 11-20 buckets are identical. The gate passed bitwise: the retrained 1m seed-0 epoch-3 checkpoint is byte-identical to the published `staged-s0-e3`, and its 15.67 (16/16/15) reproduces #155. Caveat: learning rates are #101's per-size probe choices, not re-probed for staged rows. | [model-size-at-fixed-epoch (#159)](../../issues/159), [compute-optimal-mark-28 (#101)](../../issues/101), [epoch-selection-in-behaviours (#154)](../../issues/154) |
| **One command runs the pinned best system, and width buys graded behaviours faster than verified ones** | `uv run python -m wandering_light.solve TASKS` runs `solve.BEST` on any `stack_pbe` payload and prints per-task solved and wall clock, then coverage and total clock. `BEST` is `staged-s0-e3` (staged-witness-reauthoring (#155)) at Hub `e5a0b139`, beam 64 x depth 48, guard `both`, library on, 16,384-atom state cap. On the #101 cohort, CPU, one process per cell: **180 of 300 tasks, 18 graded and 16 verified behaviours of 43, 154 s**. Beam 64 to 512 is 8x the width, and 9.1x the clock library-on (8.0x library-off), for **+1 verified behaviour** in each arm while graded goes 18 to 22; two of the four behaviours width adds are shortcuts, and **width replaces genuine programs with shortcuts**: library-off, `all_positive`'s 9 cohort tasks are solved by its genuine program on 6, 3, 1 and 0 of them across the ladder, and memorised rows rise 17 / 30 / 39 / 43. Verified behaviours are therefore **not monotone** in width (library-off 16 / 16 / **18** / 17), though verified *tasks* are (139 / 155 / 165 / 168). The #157 state cap leaves all 300 rows identical on program, executions, fuel, expansions, depth and source, and costs 0.46% of the clock. 96% of the clock goes to tasks the cell does not solve. | [best-system-command (#158)](../../issues/158), [beam-state-size-unbounded (#157)](../../issues/157), [clear-stack-pbe-v4 (#99)](../../issues/99) |
| **Running fewer searches costs verified behaviours** | The library wins the objective as `docs/metrics.md` states it -- at beam 64, 180 tasks against 143 in 154 s against 209 s, 29% fewer executions -- and at beam 256 it takes verified behaviours **18 down to 16**. The cause is the searches it skips, not the library: `b256` searched 131 of 300 tasks, and scoring the library-off cell on **only those 131** gives the same 16 and the same set. Both losses turn on cohort order -- `all_positive`'s 22-op shortcut is found at cohort position 134 and replayed to 154, where that task's own search finds the 23-op genuine program -- and a replay can only duplicate a program some search already found, so it can never add a verified behaviour and can remove one. In verified **tasks** the library wins at every width (176 / 178 / 171 / 178 against 139 / 155 / 165 / 168). What a library-on cell needs stating is that a verified count rests only on the searches that ran: 19 of `b64`'s 180. | [best-system-command (#158)](../../issues/158), [solved-program-cache (#151)](../../issues/151) |
| **A solved-program cache moves tasks, not behaviours** | `docs/metrics.md` allows a persistent library across tasks with construction charged in the same clock; no `mark-28` cell had used it. Replaying every solved program (shortest first, accepted on **shown** examples only) before searching adds 23 tasks at beam 64 and **0 verified behaviours**, while the clock *falls* and executions fall 18%. Robust over 100 exactly-simulated task orders; the replay rule changes nothing on tasks, though insertion-order and longest-first regress slightly more often than shortest-first. The `disjoint` control (replay only programs found on a *different* behaviour) shows **cross-behaviour transfer is exactly zero**. The cohort is 43 behaviours behind 300 tasks, so the cache memoises; it does not generalise. | [solved-program-cache (#151)](../../issues/151) |
| **Late-epoch training buys more shortcuts, not coverage** | 18 (seed, epoch) cells of the #101 1m v4-only arm, every distinct solved program draw-tested or witness-equal. Mean **verified** behaviours of 43 peak at epoch 3 (11.00) and do not improve after; mean **graded** behaviours peak later and stay higher. Shortcuts are there from epoch 1 and late training finds more: a graded-but-not-verified behaviour appears in 3 of the 9 epoch-1-3 cells and in 6 of the 9 epoch-4-6 cells (3 against 8 behaviour-cells), all on the leaky samplers `all_positive`, `bounds_cover_list_flag` and `aligned_matches`. Selecting on validation CE picks epoch 1-2 and 6.00 behaviours, far below any later epoch. Caveat: "epoch 3 is best" was chosen by reading the eval cohort, so it is an oracle over six values, not a deployable rule — what is deployable is *do not select on CE*. The CE penalty shrinks with data: on world-plus-v4-policy (#134)'s arms, CE-selected checkpoints verify 0.61 / 0.72 / 0.85 of the best fixed epoch's tasks for v4-only / keep-below-ablated / v4 + world (52.3 against 85.3, 62.0 against 86.0, 86.0 against 101.0, at 314k / 358k / 429k fit rows per epoch), and 0.65 / 0.87 / 0.92 of the adopted epoch 3's. The oracle-over-epochs beats the best fixed epoch by 0.33 behaviours, which is one behaviour across three seeds, so a learned search proxy has little room here. | [epoch-selection-in-behaviours (#154)](../../issues/154), [#134 epochs](../reports/world-plus-v4-policy-20260912/epochs.md) |
| **Relabelling witness rows with sub-targets loses, and v4 cannot say why** | Three arms of the #101 recipe with **identical row counts, labels, optimiser and seeds** — only each row's target differs (final output / a uniform draw from mark-free states ahead / from every state ahead). The relabelled arms lose at every epoch. Relabelling *did* break memorisation — train CE is higher and late validation CE on final-target rows is *lower* in the relabelled arms — so the registered "adds no contrast" reasoning was too strong. Dilution and train/eval target mismatch remain unseparated; the `mixed` arm that separates them is implemented and unrun. **v4 cannot answer it**: over the 43 cohort behaviours, Spearman(witness length, longest uninterrupted write run) = **+0.954**, so there is no staging variation independent of length. These cells are graded, not draw-tested, so the absolute counts are upper bounds; the arms share a corpus and budget, so the comparison between them stands. | [hindsight-subtargets (#152)](../../issues/152), [witness-trajectory-shape (#150)](../../issues/150) |
| **A floored path score destroys the beam** | Ranking on `max(log p, -tau)` per step, so one low-probability op cannot exhaust the `ln W` budget: tasks fall monotonically as tau tightens, to under a third of baseline. `tau=inf` reproduces the baseline row for row, so the implementation is sound and the idea simply fails — flooring protects wrong paths as much as right ones. | [solved-program-cache (#151)](../../issues/151) |
| **The `ln W` budget law is conservative** | `L x deficit < ln W` (witness length x mean per-step nats behind the policy's top choice) predicts behaviour coverage at 83.7% accuracy over 43 behaviours, with 0 false positives and 7 false negatives. So `ln W` *understates* the real tolerance, because dedup and the guard thin the competitor field. It needs the authored witness, so it is a diagnostic, not a solver-side familiarity function. Sizing: the 31 unsolved behaviours need a median **6.7x** shortening to fit inside beam 64, against the 0.69 nats a doubling of W buys. Caveat: scored on CUDA against cells searched on CPU, and the predicate is a hard threshold, so behaviours sitting near the boundary can flip. | [clear-stack-pbe-v4 (#99)](../../issues/99) |
| **Self-shortening the training labels is a null** | Search the train tasks, accept a shorter program only if it matches the authored witness on every shown input of every train task of that behaviour, retrain on the relabelled rows. Only **42 of the 80 shorter programs found were behaviour-equivalent**, so the gate earned its keep — but that relabelled just 8 of 159 fit behaviours, 0.2% of rows. Over nine draw-tested cells the verified deltas against matched controls **sum to exactly 0**. On raw graded counts the same cells sum to +6, which is the shortcut-finding the row above describes. The loop works; the treatment is too small. | [solved-program-cache (#151)](../../issues/151) |
| **Staged witnesses exist for the v4 train behaviours** | `experiments/staged_witnesses/v4.jsonl`: 153 of v4's 175 train behaviours rewritten as short write-run cycles by Claude Opus 5 authors, each with a **re-fused twin** (same new algorithm, cycles merged back), all 306 programs verified against the Python reference and every task pair. **143 staged** (12 of them only by the classifier's +2 branch; treat those as untreated when reusing, see #155) under three rules (no quotation over 8 atoms, no write run over 12 steps, at most 4 top-level non-write steps before a finished quotation runs), covering 88% of fused training rows; 22 are under 12 ops and keep their witness. Over the 143: ops written under a mark 84% -> 70%, closed states 14% -> 28% of ops, median executions 1 -> 4, median largest quotation 29 -> 7 atoms. **Staged is not longer**: median 0.88x the fused witness and 0.74x past 40 ops, because a pipeline replaces a packed-accumulator fold; the 12-20 bucket grows (1.67x) and 21-40 is level (1.05x). Not stageable in this basis under these rules: sorting and selection (insert bodies of 26-43 atoms) and any behaviour that needs the extremum of every prefix (10-12 atoms); a scalar extremum and any per-element question about records do stage. 6 rows are flagged contrived and 7 carry a sampler precondition the fused witness shares. Tasks, examples, splits and eval are v4's, unchanged. Policies have now been trained on it: see the next row. | [report](../reports/staged-full-20260920/README.md), [staged-witness-reauthoring (#155)](../../issues/155) |
| **Staged text gives the policy a vocabulary of cycles, not the ability to compose them** | Four arms of the #101 1m recipe differing only in the witness text of 123 treated train behaviours, 3 seeds, epoch 3, 300-task / 43-behaviour cohort, beam 64 x depth 48. **Verified behaviours per seed: fused 12.33, re-fused 12.67, staged 15.67, both 14.00**, every staged seed above every fused seed, so the *shape* does it and the new algorithms (re-fused) do not. The gain is retrieval: staging writes short cycles that are whole programs for small eval behaviours (`keep_below` is `[ lt? ] swap cons filter`, inside 7 staged train witnesses and no fused one) into the text, and the policy retrieves them. It does not displace assembly: against one fixed reference, the union of the fused, re-fused and staged train texts, behaviours solved by a program found in none of them are **level at 4.00 / 4.67 / 4.33** per seed (fused / re-fused / staged). The assembled behaviours staged verifies more often than fused (`largest_inside_interval`, a 40-op witness solved at 23 and 41 ops; `count_in_range`; `all_positive`) are verified by the re-fused control in 3/3 seeds too, so they come with the re-authored algorithms, which re-fused offsets by losing `keep_negative` and `shared_value_occurrences`. Two long fused-style behaviours are lost, and **nothing moves past 20 ops**. Per-cycle diagnostic on 14 held-out behaviours with the *next closed state as an oracle sub-goal*: the policy walks **0.795 of staged witnesses end to end against 0.152 of fused ones**, and solves 0.914 of multi-op staged transitions against 0.445. The mechanism is vocabulary: 90% of a held-out staged witness's multi-op cycles occur verbatim in the fit witnesses (41% for fused) and those are solved 0.99 / 0.86 of the time; a cycle whose text is new is rarely written in either style (0.20 / 0.16 of rows, resting on 6 distinct staged and 13 distinct fused cycles). So staged data plus oracle sub-goals is a working proposer; choosing the sub-goals is unsolved and is closed-state-value-search (#156). Validation CE again misled (`both` is the only arm whose CE does not rise and it searches worse than staged). A staged seed's beam can park on million-atom states (`dup cat`): beam-state-size-unbounded (#157). | [arms](../reports/staged-arms-20260920/README.md), [cycles](../reports/staged-cycles-20260920/README.md), [staged-witness-reauthoring (#155)](../../issues/155) |
| **A cycle library shortens a staged witness and leaves what the beam pays unchanged** | The staged corpus repeats itself in whole cycles (`[ body ] combinator`): 65 cycles recur across behaviours and cover 59.8% of staged ops, and they are semantic (max, count, sum, reverse, zip-with), the macros [macro-compression-check (#144)](../../issues/144) found absent from fused v4. The top 35 compress a held-out staged witness **1.72x in length**. Replayed under the staged-trained policies (3 seeds, epoch 3), those library cycles are 52-57% of steps and **15-17% of summed deficit**; the glue between cycles is 21-28% of steps and **61-67% of deficit** (held out: 1.75 nats a glue step against 0.18 inside a library cycle). Inside a cycle the deficit is one spike at the first body token and zero after it, so a macro, which keeps the spike and removes the tail, compresses deficit **1.01-1.02x** (upper bound 1.18-1.21x) against the 6.7x median the unsolved cohort needs ([solved-program-cache (#151)](../../issues/151)). The same fact as the row above, seen from the cost side: recurring cycles are what the policy has memorised. What is expensive is setting up the next cycle (`nil`, `0`, `dup`, `over`, `quote`), which is sub-goal choice, [closed-state-value-search (#156)](../../issues/156). Train behaviours only (no eval witness is staged); 14 held out from fitting. A library for a solver with no policy (BFS) is not measured. | [report](../reports/cycle-deficit-20260920/README.md), [mine-v4-library (#148)](../../issues/148) |
| **The beam re-converges on 5-9% of the closed states it keeps; authored alternatives almost never do** | `stack_beam`'s visited set, read by an observer (search unchanged), `BEST`'s search with the library off: a closed state already kept is reached again by a *different* route (not the node's own path folding back) for **7.2% / 7.6%** of closed retained states on the #101 cohort (world arm `1m-s0-e5` / `staged-s0-e3`), in 288 of 300 tasks, and **8.7% / 18.9%** on world-v3 eval; 5-9% of closed states counted once each. 53-78% of the meetings are at program length 6 or more, 47-71% at 10 or more, so they are not prefix identities: a no-op cycle inserted (`nil [ cons ] fold` twice), independent cycles commuted, a long detour to a small state, and bodies that differ but agree on the shown examples. The authored-pairs probe on closed-state-value-search (#156), 1 of 320, measured the wrong population: two authors pick different approaches, a beam permutes and pads one. Two things this does not license: the visited set's never-reopening loses nothing under a depth-synchronous beam (the second route is equal or longer, and the higher-scored twin wins within a layer), and whether a backup through a met state would give any state a label its own path does not is unmeasured. The set costs the beam nothing: duplicates are 2.7-7.2% of ranked successors, 2.8-7.8% of all allowed ones (the search checks only the ~5% the ranking reaches before the beam fills, and the rest are duplicates at the same rate), and 97-98% of slots fill. | [report](../reports/seen-set-collisions-20260922/README.md), [branch-and-check (#164)](../../issues/164) |
| **Certified-coverage heads (M2, M2b)** | 2026-09-24; M2 has one seed, M2b three pool-and-rollout seeds on one frozen policy. **M2:** MLP heads fit on 167 archive pairs per cycle showed no selective-prediction advantage over a distance fit or a six-feature logistic on fresh pairs. The policy improved every cycle (fresh success 0.29 to 0.43). **M2b:** with the M2 cycle-3 policy frozen, ridge logistic probes on its pooled trunk features predict reach on fresh pairs better than every control, on both the archive and the fresh fitting population. Log loss is 0.51–0.55 against distance 0.65–0.68 and cheap 0.56–0.60, and paired lineage-clustered bounds exclude 0. So M2's failure was a fitting failure. The ridge E head ranks P's misses (6 to 12% miss among the most confident 5%, against a 27 to 31% base), while RND ranks at the base rate. (Count novelty is 1.0 on every test pair by construction, since no test state is in the archive, so it cannot rank.) Ranking by the P head's own confidence, max(P̂, 1−P̂), catches misses at least as well as E on the same rows, so E's independent value is not established. **Caveats:** the registered e0 = 0.2 gate is closed because E is shrunk to its base rate, so the gate needs a quantile-set threshold; on held-out archive rollout-origin pairs (260–286 per seed) the cheap logistic beats the ridge P in all three seeds (log loss 0.528 / 0.551 / 0.582 against 0.561 / 0.560 / 0.599), and distance ties it in seed 0; test pairs are fresh proposal-style pairs only. | [novelty-reduction (#171)](../../issues/171) |
| **Certified coverage as registered measures calibration, not capability (M3)** | 2026-09-26, three seeds (0–2), one start policy. Over three cycles, an Ê-ranked attempt selector, a u-ranked control and an Ê-ranked selector imitating solved walks all raised walker success and reachable pairs over the frozen start in every seed. Post-hoc paired gains in success are adaptive +0.039 to +0.052, control +0.061 to +0.065 and solved +0.062 to +0.070, and control beats adaptive in all three seeds. Certified coverage under the registered gate did not move (adaptive −0.009 and −0.014), so the falsifier is not met in either evaluable seed. Seed 2 is not evaluable because its baseline gate was closed. Certified coverage at a fixed open share is flat at 0.40–0.43. What changes is its composition: certified-reachable rises and certified-unreachable falls. Certification tracks how well the refit P head is calibrated, not what the policy can reach. The registered readout is also dominated by gate-rung noise. A same-seed replicate moved it 0.053 (0.395 against 0.448) while walker success moved 0.002 and fixed-share coverage 0.004. With a 500-pair gate partition, a handful of misses decides the rung, and the ladder is non-monotone. The E-only gate never opened in M3; every open gate used u. Imitating solved walks lifts the Ê-ranked branch to control's level (success +0.062 over baseline), with registered coverage still flat (−0.022). E's value as a selector over P-confidence is not shown. | [novelty-reduction (#171)](../../issues/171) |
| **Short-segment data teaches the style but not the solve, and resetting the beam at closed states adds nothing new** | Short-segment-campaign (#168): train witnesses re-authored with bodies of at most 4 atoms and a closed state at least every 8 ops (148 of 148 capped), a comparing encoder (`difference`), and a segment-reset beam. The capped policies pay **0.6-0.7 raw nats per op** on held-out capped programs, against 2.7-3.1 for `staged` and 5.1-5.6 for `fused`. They verify only **12-14 of 43** on the #101 cohort, against `BEST`'s 16. Segment-reset adds at most 1 at 20-40x the fuel, and **no segment-reset cell verifies a behaviour outside `BEST`'s set**. Ranking each segment from its own root keeps the witness state in the top 64 far more often (0.50 against 0.32 on train) and verifies no more. Yet 101 of the 235 produced train witness states still rank below 64, so ranking and proposal both remain open. The only new behaviours came from a wide beam at 2-4x flat-48's depth: `BEST` 17 under the widening control. Reading: NEITHER on the cells searched, seed 0 only; the fused and staged / difference families were not searched. | [report](../reports/short-segment-20260924/README.md), [short-segment-campaign (#168)](../../issues/168) |

**Semantic program embeddings.** No detectable benefit, with a coverage ceiling. Archive the front end for this fit-only bank on these skeleton-disjoint tasks. The bank covered only 4–6 of 120 tasks, with four confirmed and two unresolved. Even perfect lookup with I/O's observed fallback solves would miss the registered three-solve gate once paired uncertainty is included. I/O verified five tasks through fallback, against six each for BEST and shortest-first plus BEST. All four I/O bank returns failed hidden grading. The separate experimental program retriever reached 70.0% alternate-program recall@10 on 65 behaviours after training with execution-derived positives.

The 1 s wall-clock budget ran under launch load averages of 42.2/34.5/28.8 on 16 logical CPUs. The bank audit (18:00–18:24 Pacific) overlapped the timed pass (18:02:43–18:10:31), departing from the registered serial timing. Back-to-back attempts per task and balanced arm orders kept the contention roughly comparable.

[Record](../hypotheses/program-embeddings.md) · [Comparison](../reports/program-embeddings-20261024/README.md) · [semantic-program-embeddings (#189)](https://github.com/abhishekraok/wandering-light/issues/189)

## Future work

**For a new session, start with [the short run](GUIDE.md#run-the-one-pass-learner-on-training-tune)**
and [the experiment index](GUIDE.md#resume-the-traced-learning-experiments).
The target is more correct programs at a fixed cost for practice,
fitting, search and verification together. On `stack_pbe_traced_v1`
dev, keep 100k practice attempts, selective verification, 96 learned
functions and the PCG optimizer. The [short deployment](../hypotheses/traced-selective-verification.md#a-shorter-dev-job-improves-from-6350-to-6583)
at 100k solves 65.83%. [Combining verified practice and
extra questions](../hypotheses/traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev)
at 175k solves **67.83%**. Wrong answers rise from
19.33% to 20.67%. For the same answers add `--compile-loops`
to practice and deployment. [The public compiler](../hypotheses/traced-specializing-execution.md#the-public-loop-compiler-saves-time-even-after-a-build)
saved **16.17% CPU and 13.46% elapsed** in the full job, or
15.06% and 8.13% charging a separate search build.
The [public procedure](GUIDE.md#learn-when-to-accept-an-early-answer)
saved 4.12% CPU and 3.28% elapsed against ordinary 100k,
with a [small overrun against history](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-combined-solver)
in one repeat. A [later comparison](../hypotheses/traced-sampling-deep-practice.md#full-practice-still-leads-on-reused-dev)
saved 3.53% CPU and 2.39% elapsed against ordinary but exceeded
both historical clocks by over 10%. Compare in the same run.
[At 400k](../hypotheses/traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
it solves 67.50%. With the [larger budget](../hypotheses/traced-revising-practice.md#what-faster-training-buys-on-traced-dev), use 500k
for one deployment at 67.67%. For long or repeated use compare
three stages with corrections and 1M indexed search at 69.50%.
These scores use different budgets on a reused dev set.
[Probe return types before practice](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-answers-and-most-of-the-savings)
to reproduce the 100k answers with 8.97% less CPU and 6.94%
less elapsed time. The inferred types can miss exceptions.

**Decide what to try next.** Use training tune for a screen,
then fit without the scoring sources and pair outcomes by
generating program. Choose affordable search limits from
whole-job CPU and elapsed before comparing grades. Keep
dev for a frozen comparison. The locked test remains closed.

| Direction | Next experiment | Key control |
|---|---|---|
| Solve more at a fixed cost | Keep [verified practice](GUIDE.md#learn-when-to-accept-an-early-answer), `--compile-loops` and 175k. Evaluate gains on [identical requests under several fits](../hypotheses/traced-finding-an-output-transformation.md#different-practice-on-identical-requests). | [Matching past action use](../hypotheses/traced-conserving-action-counts.md) overcorrected. Score whether a new prediction changes a useful computation and charge its full cost. |
| Learn from less supervision | [Share on ties](../hypotheses/learning-shared-functions-from-tests.md#reuse-breaks-ties-across-domains) for mixed changes. [Simple tests first](../hypotheses/learning-shared-functions-from-tests.md#starting-from-simple-tests-saves-work-and-loses-some-programs) used fewer calls but missed the primary accuracy target. | Compare perceived overlap to actual sharing in unfamiliar programs. Use the earlier guesses as a strong control. |
| Decide what to observe | Choose whether to ask about a [missing input connection](GUIDE.md#choose-a-lesson-from-current-knowledge) based on how often the learner will call the function. | Withhold later requests when making the decision. |
| Make learned programs cheaper | Predict which computations will actually change after an update from comparable practice traces under each policy. | [Predicting whether a request supplied a correction](../hypotheses/traced-selecting-a-policy.md#correction-likelihood-predicts-a-lesson-better-than-its-use) failed to improve the choice. Separate fixes from newly broken successes and charge for duplicate practice. |
| Generalize beyond the stack | [Test transfer on fresh sources](../hypotheses/learning-by-agreement-between-forecasts.md#future-work) with [ForecastMemory](GUIDE.md#use-forecast-memory) at 90k against fixed 100k and equally affordable local learning. [The ready donor](../hypotheses/learning-by-agreement-between-forecasts.md#a-ready-donor-improves-the-overall-score-at-the-original-time-budget) improved fixed costs by 0.71 points but missed the longer-task target. | Use the mean similarity, standardized features and no previous source overlap. Then measure the effect of removing a random earlier solution on later solves. Include the cost of learning that effect. |

### Evidence by research question

<details>
<summary>When can the solver skip work?</summary>

* [Delaying whole groups](../hypotheses/traced-delaying-families-of-calls.md#charging-for-proposals-before-executing-them-saves-work) left 12.52% of proposals unexecuted, with wrong type predictions and no elapsed saving after inference.
* [Losing a required distinction](../hypotheses/traced-preserving-distinctions.md#a-conflict-delays-many-attempts-and-few-executions) flags 32.79% of proposals after learning but might save only 2.33% of executions.
* [Probing before practice](../hypotheses/traced-delaying-families-of-calls.md#probing-before-practice-makes-the-first-search-cheaper) saved 12.39% CPU and 10.47% elapsed with identical lessons.
* [Predicting output ranges](../hypotheses/traced-delaying-families-of-calls.md#output-ranges-exclude-valid-answers-and-leave-little-work-to-avoid) left at most 3.21% of executions in the measured groups and excluded the last step of at least 5.49% of verified programs. Keep type delays alone.
* [Checking cached mismatches](../hypotheses/learning-which-call-is-unnecessary.md#cached-counterexamples-usually-leave-the-call-necessary) could reject 5.57% of first checks as a share of all executions. Reuse and later demand left 1.23% of executions and 0.79% of fuel.
* [Changing one argument](../hypotheses/traced-learning-domains.md#additional-probes-catch-fewer-valid-inputs-but-still-flag-answers) reduced false rejection on synthetic inputs but still flagged calls inside 0.785% of practice answers.
* [Early practice](../hypotheses/traced-learning-domains.md#practice-refutes-mistakes-but-leaves-little-work-to-avoid) refuted every restriction that would have affected a returned answer on later sources. Only 5.47% of fuel remained flagged. Keep the calls.
* [Reinvestment](../hypotheses/traced-delaying-families-of-calls.md#extra-search-gains-less-than-a-quarter-point) reached 75.99% versus 75.74% with 0.008% elapsed room, or 75.89% fitting every repeat.
* [Inheriting the result kind](../hypotheses/traced-delaying-families-of-calls.md#inheritance-saves-calls-and-misses-the-larger-budget) saved 8.94% CPU and 6.44% elapsed at the same limit. At 150k elapsed exceeded budget by 0.82%.
* [Delaying groups of calls and verifying early](../hypotheses/traced-delaying-families-of-calls.md#early-verification-and-delayed-execution-save-different-work) paid for 175k instead of 100k. The solve gain of 0.58 points [0.00, +1.20] remains uncertain.
* [Initial prices based on computation alone](../hypotheses/traced-learning-prices-without-requests.md#operation-cost-predicts-time-better-than-usefulness) saved 12.19% CPU and lost 4.81 points on tune. Keep the initial expert prices.
* [Learning when to stop](../hypotheses/traced-pricing-answers.md#a-learned-early-exit-fits-twice-the-limit-and-gains-three-quarters-of-a-point) with delayed practice improved 75.74% to 76.47% on exclusions and saved 6.68% CPU and 3.70% elapsed. The simpler exit rules were competitive.
* [Predicting early exits on dev](../hypotheses/traced-pricing-answers.md#prediction-saves-time-at-200k-on-dev-and-misses-the-smaller-budget) saved 6.73% CPU and 5.38% elapsed at 200k for 67.00% solved, with no clear advantage over ordinary 100k within the smaller budget.
* [Public commands](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-answers-and-most-of-the-savings) kept those answers and saved 6.31% CPU and 4.20% elapsed. Probing alone in practice at 100k retained 65.83% solved at 8.97% less CPU and 6.94% less elapsed.
* [Asking extra questions with the predictor](../hypotheses/traced-pricing-answers.md#more-solves-from-the-extra-questions-alone) reached 77.32% versus 75.60% on training tune at 200k. Predicting on the generated questions changed 0.00% of final answers.
* [Extra questions at a measured limit](../hypotheses/traced-pricing-answers.md#more-questions-fit-the-same-budget-and-improve-solves) improved solves from 75.74% to 77.35% on excluded sources with 2.86% less CPU and 0.44% less elapsed. Waiting reached 77.11%.
* [Combined solver on traced dev](../hypotheses/traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev) raised 65.83% to 67.83% with 3.00% less CPU and 2.66% less elapsed on the tighter budget. Wrong answers rose from 19.33% to 20.67%. Waiting reached 67.67%.
* [Reproducing the short job](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-combined-solver) with the [public commands](GUIDE.md#learn-when-to-accept-an-early-answer) matched every answer and saved 4.12% CPU and 3.28% elapsed against a simultaneous ordinary control. A repeat exceeded the historical CPU budget by 0.04%.
* [Forecasting whether to check](../hypotheses/traced-choosing-when-to-check.md#a-useful-forecast-still-makes-search-slower) kept 94.57% of correct early exits but raised search CPU by 5.22%. Even perfect selection would add only 0.05 points on excluded training sources at 200k.
* [Near matches and mistakes](../hypotheses/traced-agreement-across-searches.md#near-matches-predict-mistakes-on-new-problems) reduced squared error of predicted correctness by 3.71% on excluded sources. A rival fitting all but one example was present on 36.34% of wrong answers and 7.62% of correct ones.
* [Reviewing the riskiest answers](../hypotheses/traced-agreement-across-searches.md#selecting-likely-errors-buys-expensive-reviews) added just 0.15 points at 23.80% extra attempts.
* [Choosing a challenger](../hypotheses/learning-which-answer-to-challenge.md#repricing-the-first-answer-finds-cheaper-disagreements) Forecasting how much more the initial program would cost under a different policy found a 1.51 point opportunity. Earlier answers gained 0.34 and lost on longer programs.
* [Looking just beyond the first match](../hypotheses/traced-search-for-disagreement.md#a-short-continuation-finds-useful-alternatives) reveals potential repairs on 1.95% of excluded requests for 0.47% more proposals. A preference is still needed.
* [Judging which inputs to ignore](../hypotheses/traced-search-for-disagreement.md#practice-errors-improve-the-preference-but-only-reach-a-tie) tied the first answer at 128 extra attempts. Studying only successes cost 0.44 points.
* [Learning the value of switching programs](../hypotheses/traced-search-for-disagreement.md#the-selector-trained-on-harmless-changes-switches-too-often) lost 2.97 points at 512 extra attempts. A separate change predictor limited that loss to 0.93.
* [Practicing changes on unfamiliar sources](../hypotheses/traced-search-for-disagreement.md#the-learner-needs-a-different-balance-of-repairs-and-spoils) predicted the fraction of helpful revisions better. The best selector gained an uncertain 0.29 points on excluded training sources. Keep the first answer.
* [Comparing answers at common prices](../hypotheses/learning-which-answer-to-challenge.md#the-choice-improves-only-on-shorter-programs) Gains on short programs missed the longer ones. No single reviewer passed.
* [Review without another fit](../hypotheses/learning-which-answer-to-challenge.md#the-same-learner-seldom-corrects-itself-by-changing-advice) A strict deadline and changing the strength of advice left only 0.05 points available at the primary limit.
* [Discarding doubtful practice answers](../hypotheses/traced-agreement-across-searches.md#cleaner-practice-lessons-lose-useful-experience) raised lesson accuracy to 84.19% from 79.17% but solves fell from 75.21% to 74.57%.
* [Verifying those lessons](../hypotheses/traced-agreement-across-searches.md#checking-just-the-doubtful-lessons-fails-to-improve-learning) spent grades on 13.70% of submissions and solved 75.06% versus 75.21% with no grades. Check all submissions when possible to reduce wrong answers.
* [Checking only priorities](../hypotheses/learning-which-solutions-to-verify.md#feedback-helps-decide-when-to-use-an-invention) with functions invented from every submission reached 75.74% at 100k. On 4+ it gained 1.97 points [0.28, 3.70] over trusting all submissions.
* [Choosing influential grades](../hypotheses/learning-which-solutions-to-verify.md#finding-influential-mistakes-does-not-improve-solving) found 36.68% of mistakes at 25.00% of checks. The student solved 70.45% vs 70.77% with random checks. Keep individual grades when available.
* [Pooling success counts by action](../hypotheses/learning-from-aggregate-feedback.md#overlapping-groups-teach-more-than-a-random-subset-of-grades) reached 71.02% vs 70.40% with individual checks at 61.60% of the bits. Compress both formats before drawing a conclusion.
* [Compressing successful action totals](../hypotheses/learning-from-aggregate-feedback.md#compressed-individual-grades-narrow-the-gap) At 49.97% of raw bits, pooled grades solved 75.55% vs 75.40% for compressed individual grades. Keep full feedback when available.
* [Choosing a compact practice exam](../hypotheses/traced-teaching-with-fewer-examples.md#unusual-pairs-miss-many-errors-as-a-first-test) with text features rejected 89.17% of existing mistakes at half width, versus 86.07% for random selection. The first test missed many.
* [Starting with a typical pair](../hypotheses/traced-teaching-with-fewer-examples.md#a-typical-first-example-helps-once) caught 61.96% of mistakes on the first test. At half width it tied random selection.
* [Changing the practice exam](../hypotheses/traced-teaching-with-fewer-examples.md#diversity-gives-more-correct-lessons-with-no-clear-benefit-on-new-requests) raised verified practice from 70.04% to 74.72%. Tune solves fell by 0.34 points at both limits. Keep the original exam.
* [Separating what the teacher changes](../hypotheses/traced-teaching-with-fewer-examples.md#a-different-exam-helps-prices-but-hurts-function-selection-on-tune) estimated +0.52 points from price lessons, −0.69 from functions and −0.09 from stopping. All intervals include zero.
* [Correcting only price lessons](../hypotheses/traced-teaching-with-fewer-examples.md#correcting-failed-answers-for-prices-alone-misses-the-target) changed practice verification from 67.36% to 73.45% and tied average tune solves at 76.46%. Retrying blanks added nothing.
* [Adding deep price lessons](../hypotheses/traced-teaching-with-fewer-examples.md#the-price-gain-comes-from-adding-lessons-and-changing-paths) improved tune from 77.15% to 78.18%. Keeping old successes mattered. This paid for both teachers.
* [Short retries inside practice](../hypotheses/traced-teaching-with-fewer-examples.md#a-short-retry-adds-useful-lessons-inside-the-original-attempt-limit) raised average tune from 77.15% to 78.01%, adding 1.20% practice executions. The lower bound touches zero.
* [Pricing the inline retry](../hypotheses/traced-teaching-with-fewer-examples.md#a-retry-pays-for-more-lessons-but-misses-on-long-programs) gave 77.50% versus 77.30% after shortening deployment. Longer programs fell from 64.89% to 64.19%. Keep ordinary practice.
* [Predicting where corrections help](../hypotheses/traced-selecting-a-policy.md#correction-likelihood-predicts-a-lesson-better-than-its-use) gave 79.91% AUC on which tasks yield a correction but solved 77.55% versus 77.59% with all updates. This is a replay at equal attempt limits.
* [New views of the same verified solution](../hypotheses/traced-consistent-views.md#a-new-view-of-a-verified-solution-misses-the-solve-threshold) reached 77.32% versus 77.15% on tune. Keep the original view. Extra practice pairs appear more useful for finding another solution.
* [Paying once for unfamiliar calls](../hypotheses/traced-nested-languages.md#a-shared-charge-rarely-gets-shared) lowered tune solves from 77.32% to 75.26%. Only 0.93% of correct direct forward answers at ordinary prices would qualify for a discount.

</details>

<details>
<summary>Which search deserves more time?</summary>

* [Stopping early](../hypotheses/traced-compute-allocation.md#the-practice-cutoff-does-not-improve-traced-dev) reached 66.00% versus 66.17% on reused dev.
* [Changing prices after failure](../hypotheses/traced-pricing-remaining-work.md#better-late-predictions-did-not-buy-solves) tied at 75.74% on excluded sources.
* [Most of the forecast gain](../hypotheses/traced-pricing-remaining-work.md#the-forecast-mostly-helps-on-questions-already-solved) came on common successes.
* [Testing where a candidate works](../hypotheses/traced-behavioural-evidence.md#the-local-domain-seldom-distinguishes-competing-answers) rarely separated right and wrong.
* [Preferring less work](../hypotheses/traced-regularizing-by-computation.md#faster-explanations-can-lose-correct-answers) saved 8.66% fuel on shared successes and lost 1.02 points.
* [Wrong early answers](../hypotheses/traced-where-search-can-help.md#errors-arrive-early-and-blanks-cost-the-most-per-request) offer more potential repairs than blanks.
* [An earlier fit](../hypotheses/traced-where-search-can-help.md#most-available-repairs-arrive-too-late) recovered at most 0.10 points under 5% extra attempts.
* [Varying the output length](../hypotheses/traced-learning-from-totals.md#no-recovered-answer-needs-a-hidden-boundary) offered nothing beyond an ordinary map.
* [Recognizing operations](../hypotheses/traced-recognizing-computations.md#the-individual-operations-are-predictable) cut action loss 58.00% but gained just 0.19 points when ranking programs.

</details>

<details>
<summary>Can a known solution predict search cost?</summary>

* [Reducing estimated uncertainty](../hypotheses/traced-sampling-deep-practice.md#the-policy-improves-slightly-and-longer-solves-slip) lost 0.35 points at 4+ versus random continuation at matched attempts.
* [Predicting late search updates](../hypotheses/traced-sampling-deep-practice.md#the-early-learner-solves-more-unfinished-requests-but-predicts-little-of-the-update) used 12.29% of the remaining attempts to solve 26.80% versus the teacher’s 24.49%. The best fixed weight reduced gradient variance by 11.38%, below target.
* [Running short practice directly](../hypotheses/traced-sampling-deep-practice.md#ordinary-short-practice-reproduced-the-prefix) reproduced 100% of the provisional decisions and attempt counts on training folds. Recreated both fits exactly with the existing solver.
* [Letting the student finish practice](../hypotheses/traced-sampling-deep-practice.md#rebuilding-after-a-short-student-search-preserves-more-of-the-solve-rate) and rebuilding from verified solutions used 43.07% of full practice attempts. Transfer reached 77.16% versus 76.94% for full practice and 76.50% keeping the first library. Price both fits before adopting.
* [Paying for student practice](../hypotheses/traced-sampling-deep-practice.md#changing-teachers-saves-time-with-a-loss-on-longer-problems) saved 16.98% CPU and 7.09% elapsed at 200k, solving 77.20% vs 77.30%. With the savings spent, 77.45% still trailed at 4+.
* [Public student practice](../hypotheses/traced-sampling-deep-practice.md#public-student-practice-reproduced-the-lessons-and-saved-time) reproduced the answers at 200k and saved 16.66% CPU and 5.25% elapsed. 250k fit every order in both comparisons.
* [Shorter practice on reused dev](../hypotheses/traced-sampling-deep-practice.md#full-practice-still-leads-on-reused-dev) saved 16.36% CPU and 6.79% elapsed with a student at 175k. Solves fell from 67.83% to 67.33%, even after spending the savings.
* [A smaller paid job](../hypotheses/traced-fast-bootstrap.md#short-practice-leads-inside-the-budget-but-misses-the-stronger-check) on excluded sources solved 75.11% with 20k practice and 50k deployment. Fixed search reached 73.79% inside the budget and 74.57% covering both clocks. The latter difference is uncertain.
* [Disabling the first inventions](../hypotheses/traced-inventing-small-functions.md#earlier-inventions-change-which-lessons-survive) while holding prices fixed reduced later solves from 77.16% to 76.60%, with an uncertain overall effect. Changing how shared successes were expressed gave an initial +0.84 points at 4+.
* [Rechecking the expression effect](../hypotheses/traced-inventing-small-functions.md#the-expression-effect-did-not-replicate-on-separate-sources) on separate sources gave −0.07 points on 4+ [−1.30, +0.98]. Neither component replicated.
* [Share credit among descriptions](../hypotheses/learning-from-several-descriptions-of-one-program.md#summing-descriptions-improves-prediction-more-than-search) Averaging by frequency shortened predictions of excluded solutions by 0.45%, with no solve gain at 175k on tune.
* [Changing teachers on typed lists](../hypotheses/search-learning-across-machines.md#a-short-student-restart-loses-on-typed-lists) lost 0.85 points on new inputs. A learned restart recovered 3.61% of unfinished requests vs 3.78% by continuing.
* [Remembering earlier typed calls](../hypotheses/search-learning-across-machines.md#free-repeats-recover-practice-solutions-but-little-transfer) for free let the student recover 12.77% vs 12.66% for the teacher, but later solves were 40.74% vs 41.30%.
* [Which requests get solved](../hypotheses/search-learning-across-machines.md#a-bias-in-which-requests-get-solved-can-survive-retraining) explained most of the loss on typed lists, −0.48 points [−0.78, −0.17]. On stack the same contrast was +0.23 [−0.37, +0.83].
* [Discounting calls favored by the student](../hypotheses/search-learning-across-machines.md#the-price-change-identifies-the-solver-better-than-it-guides-learning) ranked exclusive successes correctly 95.89% on typed lists and 81.53% on stack. Later solves moved +0.28 and −0.19 points, with no clear lead over shuffled weights.
* [On fresh typed goals](../hypotheses/search-learning-across-machines.md#discounting-favored-calls-helps-on-fresh-goals-for-typed-lists) targeting beat shuffled weights by +0.18 points [+0.10, +0.27] but still trailed the original teacher by 0.25. Same roots and training fits.
* [Deferring invention](../hypotheses/traced-sampling-deep-practice.md#a-simpler-intermediate-learner-loses-useful-lessons) to the final learner lost 0.66 points even with the same PCG optimizer. A simpler ridge estimate solved 76.45% vs 77.16% with invention.
* [Using a known solution and counting competitors](../hypotheses/traced-predicting-search-changes.md#the-price-and-the-competition-predict-who-finishes-sooner) predicted the faster student on 82.80% of covered comparisons.
* [Rescaling by the square root](../hypotheses/traced-predicting-search-changes.md#half-the-predicted-change-in-log-volume-works-better) reduced effort error 55.31% on identical answers.
* [After learning prices](../hypotheses/traced-predicting-search-changes.md#reprice-the-computation-when-the-language-changes), budget error fell from 9.58% to 3.29%.
* [Re-encode old solutions](GUIDE.md#estimate-a-change-in-search-effort) when the available functions change.
* The [estimate](../hypotheses/traced-predicting-search-changes.md#forecasting-costs-less-than-7-of-rerunning-search) used 6.16% of rerun CPU.
* [Delaying a rejected answer](../hypotheses/traced-predicting-search-changes.md#delaying-a-known-mistake-helps-when-it-would-recur) predicted 93.52% of solve differences when it recurred and 50.45% with a different mistake.
* [Verified answers alone](../hypotheses/traced-predicting-search-changes.md#large-revisions-transfer-and-small-ones-are-hard-to-rank) ranked different strategies at 92.93% but random lesson sets at 44.37%. Use this for broad comparisons only.

</details>

<details>
<summary>Which lessons improve later search?</summary>

* [Correcting practice](../hypotheses/traced-revising-practice.md#a-second-pass-does-not-beat-spending-the-time-on-new-problems) raised practice from 69.80% to 84.56% but [one pass with more search](../hypotheses/traced-revising-practice.md#what-faster-training-buys-on-traced-dev) still cost less for a short job.
* [Discarding rejected behavior](../hypotheses/traced-asking-for-feedback.md#a-wrong-verdict-can-rule-out-many-programs-at-once) corrected 30.87% of practice errors against 17.02% on the first student answer. A bit separating the top alternatives reached 35.39%.
* [Teaching a corrected answer](../hypotheses/traced-asking-for-feedback.md#correcting-the-current-answer-does-not-guarantee-better-lessons) with a bit raised forward corrections to 45.37% from 39.02% but later solves stayed at 77.16% against leaving those mistakes alone. Excluding the rejected behavior alone gave 77.52%, with an uncertain lead.
* [Planning binary questions](../hypotheses/traced-asking-for-feedback.md#two-bits-leave-little-room-for-better-selection) recovered 87.78% of possible corrections at 10k with two bits. Just 0.54 points remained for a better choice among those proposals. Try generating better programs first.
* [Checking close alternatives](../hypotheses/traced-asking-for-feedback.md#the-smallest-price-gap-is-a-strong-rule-for-using-scarce-replies) gave 65.32% at 10k with replies on 8.57% of requests, versus 64.45% choosing randomly. Learning the benefit reached 65.15%.
* [Using the first failure during search](../hypotheses/traced-asking-for-feedback.md#searching-with-the-failed-check-repairs-more-programs) recovered 43.14% of rejected answers at 10k versus 38.29% filtering. The trials solved 59.69% and 59.28% across all requests. No change to deployment.
* [Searching for disagreement](../hypotheses/traced-search-for-disagreement.md#the-next-ordinary-candidate-offers-more-room-to-improve) offers 1.85 points at 10k with perfect selection against 2.14 for taking the next ordinary candidate as the alternative. Always switching drops to 48.03% from 63.47%.
* [Reproducing the output distribution](../hypotheses/traced-reproducing-the-outputs.md#the-closer-output-distribution-spoiled-more-good-answers-than-it-repaired) reduced solve from 63.47% to 62.10% on excluded training sources, even with free alternatives.
* [Learning a coarse model of execution](../hypotheses/traced-learning-abstract-executions.md#conditioning-on-available-inputs-helps-short-forward-searches) improved short forward search from 63.47% to 64.10% by conditioning on available inputs.
* [Dropping arguments after a blank](../hypotheses/traced-choosing-arguments.md#easier-questions-help-more-after-a-short-search-misses) improved 10k forward search from 63.47% to 64.20% with 38.37% more attempts. Trying fewer arguments first lost correct answers.
* [With backward search](../hypotheses/traced-choosing-arguments.md#backward-search-leaves-few-blanks-for-smaller-problems) a smaller problem after a blank improved 75.11% to 75.21% at 50k with 15.84% more attempts. Dropping apparently unnecessary reads lost 1.56 points.
* [Replacing answers after dropping inputs](../hypotheses/traced-choosing-arguments.md#the-right-replacement-often-reads-entirely-different-inputs) rarely worked. At 50k the original price rule gained 0.15% and lost 0.05%. A strict subset of reads could fix at most 0.49%.
* [Tracing the work behind competing proposals](../hypotheses/traced-learning-from-search-boundaries.md#tracing-competing-programs-predicts-the-cheaper-search) predicted the cheaper search with 86.17% accuracy at fixed answer price, versus 77.76% using only final calls. No solve claim.
* [Pricing the competition](../hypotheses/traced-learning-from-search-boundaries.md#prices-learned-from-competing-programs-help-forward-search) improved short forward solves from 63.47% to 64.30% using no new grades. The correction still has to pay for work on earlier problems.
* [With the stronger solver](../hypotheses/traced-learning-from-search-boundaries.md#the-correction-also-helps-the-stronger-solver) counting final calls raised 72.04% to 73.02% at 10k. At 50k full credit raised 4+ from 59.41% to 60.96%. Extra practice is unpaid.
* [Counting actual calls on verified problems](../hypotheses/traced-learning-from-search-boundaries.md#simple-estimates-miss-much-of-the-improvement-from-observed-calls) gained 0.78 points at 10k over assuming uniform competition. The simple estimates missed the threshold.
* [Brief observations on all practice](../hypotheses/traced-learning-from-search-boundaries.md#brief-searches-on-every-problem-keep-most-of-the-improvement) retained 72.97% at 10k with 3.40% of the observation attempts. Compare clocks next.
* [Charging for brief observations](../hypotheses/traced-learning-from-search-boundaries.md#brief-observations-still-cost-too-much) left 72.97% vs 73.50% for ordinary search within median budgets. The difference is uncertain. Fitting CPU more than doubled.
* [Pooling observations across similar operations](../hypotheses/traced-learning-from-search-boundaries.md#argument-count-predicts-competition-better-than-price-alone) used 3.28% of observation attempts and raised 72.04% to 72.58% at 10k. Counting arguments helped. The gain missed the timing threshold.
* [Counting possible programs](../hypotheses/traced-learning-from-search-boundaries.md#counting-possible-programs-nearly-matches-executing-them) reached 72.87% at 10k vs 72.04% ordinary, near 72.97% from extra execution. At 50k counting tied. Timing next.
* [Paying to count programs](../hypotheses/traced-learning-from-search-boundaries.md#counting-costs-less-than-observing-but-extra-search-catches-up) gave 72.87% at 10k vs 72.72% at 12.5k, the first ordinary limit covering median CPU and elapsed. No reliable advantage.
* [Accounting for reads in expression trees](../hypotheses/traced-pricing-tree-inputs.md#a-smaller-input-charge-helps-at-the-shorter-limit) raised short solves from 72.04% to 72.77% by halving the read charge. A surcharge estimated from verified trees reached 72.67%.
* [Timing the read charge](../hypotheses/traced-pricing-tree-inputs.md#both-price-rules-fit-on-median-time) confirmed 72.77% vs 72.04% on excluded groups. Both clocks fit with half charge in every order.
* [Confirming prices on training tune](../hypotheses/traced-pricing-tree-inputs.md#only-the-learned-surcharge-qualifies-on-training-tune) found only the learned surcharge with full practice qualified, 78.01% vs 77.32% at 175k. The gain is uncertain and CPU rose 1.24%.
* [Charging for the surcharge on reused dev](../hypotheses/traced-pricing-tree-inputs.md#the-surcharge-ties-the-original-learner-on-reused-dev) gave 67.83% with both learners. The surcharge at 150k fit every order against 175k. Keep the original prices.
* [Count different uses of an operation](../hypotheses/traced-pricing-by-variety-of-use.md#different-surrounding-programs-do-not-improve-the-prior) The change affected 75.41% of prices and 8.25% of answers on training tune. Solves slipped from 77.32% to 76.98% at 175k.
* [Charging for planning](../hypotheses/traced-learning-abstract-executions.md#more-search-beats-the-planner-after-charging-for-it) left the stronger solver at 72.38% vs 73.50% with more ordinary search inside budget.
* [Replacing the tree with read counts](../hypotheses/traced-learning-abstract-executions.md#counting-reads-leaves-little-of-the-planning-gain) reached 63.76% vs 63.47% for the ordinary learner at 10k on excluded sources. No simpler forecast passed.
* [Learning when a call cannot finish](../hypotheses/learning-when-a-call-cannot-finish.md#a-single-item-can-rule-out-a-final-call) raised solve on typed lists from 39.89% to 41.54% at the same call limit with learned inverses in the first order.
* [Paying for the mismatch table](../hypotheses/learning-when-a-call-cannot-finish.md#remembered-mismatches-improve-forward-search-at-lower-cost) improved forward search from 36.91% to 38.92% on original and 35.69% to 37.38% on changed targets. More search won with inverses.
* [Waiting to look up a state](../hypotheses/learning-when-a-call-cannot-finish.md#waiting-to-look-up-a-state-saves-time-in-forward-search) saved 4.25% and 3.30% CPU on forward searches at the same answers. With inverses, keep ordinary search.
* [Restarting from promising values](../hypotheses/learning-where-to-restart-search.md#restarting-helps-on-long-paths-but-falls-short-overall) raised long-path solves from 4.79% to 7.05% on typed lists. The overall change from 36.01% to 36.81% was inconclusive.
* [Conditioning prices on available choices](../hypotheses/action-prices-and-available-choices.md#local-prices-hurt-on-input-types-and-tie-on-output-types) lost on typed lists. At half strength dividing by result frequency reached 43.19% vs 43.14%, an uncertain difference.
* [Stopping a branch that lost a distinction](../hypotheses/traced-preserving-distinctions.md#a-lost-distinction-rules-out-the-remaining-branch) raised typed inverse search from 39.89% to 43.14%. Predicting those failures from old calls reached 44.10% at the same call limit.
* [Checking the result before expanding a branch](../hypotheses/traced-preserving-distinctions.md#both-search-directions-benefit-from-rejecting-lost-distinctions) improved typed inverse search from 39.38% to 42.59% and 38.76% to 42.34% on changed destinations. Delaying known mismatches added a further gain only in forward search.
* [The reusable typed solver](../hypotheses/traced-preserving-distinctions.md#the-public-solver-preserves-every-search-decision) reproduced 100% of the prototype decisions. With inverses, pruning saved 7.76% CPU and 7.37% elapsed on the original targets.
* [Fitting partway through practice](../hypotheses/traced-learning-before-finishing-practice.md#an-intermediate-fit-saves-attempts-but-takes-longer) saved 11.15% of attempts yet took longer.
* [Updating counts by type](../hypotheses/traced-learning-while-practising.md#counting-by-type-helps-in-practice-but-does-not-cut-time) raised practice solves from 69.80% to 71.12% and tune from 74.91% to 75.26% at similar cost.
* [At half the practice depth](../hypotheses/traced-learning-while-practising.md#shorter-practice-ties-with-and-without-updates) both learners reached 74.23% on tune.
* [Adding an execution cost to the counts](../hypotheses/traced-learning-while-practising.md#both-combined-rules-retain-the-tune-score) held 74.91% on tune with 19.83% less total CPU. Using length saved 15.80%.
* [Spending the savings](../hypotheses/traced-learning-while-practising.md#learning-the-cost-buys-more-search-with-an-uncertain-solve-gain) on excluded sources gave 76.26% versus 75.74% for ordinary practice and 76.07% for length alone, with uncertain differences.
* [Updating prices with early exits](../hypotheses/traced-learning-while-practising.md#cheaper-practice-lost-too-much-at-the-shorter-limit) saved 19.98% CPU and 12.29% elapsed against early exits alone and lost 0.80 points at 100k. Both solved 75.60% at 250k on tune.
* [Pricing the whole attempt](../hypotheses/traced-pricing-whole-attempts.md#charging-for-the-rest-of-the-solution-recovers-long-answers) tied the square-root rule on tune at 74.91%.
* [Bounding work inside a call](../hypotheses/traced-pricing-execution.md#scaling-a-call-limit-by-the-request-misses-expensive-solutions) saved 12.92% CPU on tune at the cost of 2.41 solve points. Keep the ordinary allowance.
* [Limiting intermediate sizes](../hypotheses/traced-learning-the-size-of-a-computation.md#limiting-intermediates-removes-useful-programs) saved 15.83% of VM calls at 175k but lowered training tune from 77.32% to 74.23%.
* [Randomly continuing practice](../hypotheses/traced-sampling-deep-practice.md#inverse-weighting-helps-on-late-problems-and-hurts-the-full-policy) retained 95.43% of verified lessons. Doubling late examples helped on late labels and hurt overall.
* [Correcting just the frequency prior](../hypotheses/traced-sampling-deep-practice.md#the-conditional-update-accounts-for-most-of-the-divergence) made little difference.
* [Learning a distance between requests](../hypotheses/learning-how-to-read-search-memory.md#better-predictions-fail-to-identify-the-best-search) lowered held operation loss by 0.60% at 25% retrieval. With a marginal prior and 50% retrieval the 175k tune solve rate reached 78.35% despite higher loss.
* [Retrieving old programs without the conditional model](../hypotheses/learning-how-to-read-search-memory.md#retrieval-loses-on-excluded-program-sources) lost on excluded sources, from 77.20% to 76.18% at 175k. Keep the conditional model.
* [Replacing the memory with decision trees](../hypotheses/learning-how-to-read-search-memory.md#a-more-expensive-summary-misses-the-average-target) gained an uncertain 0.69 points at 175k and lost 0.34 points at 10k. Dense leaves made the model larger.

</details>

<details>
<summary>How useful are the first easy solutions?</summary>

* [Learning from easy answers](../hypotheses/traced-shallow-to-deep.md#easy-answers-help-set-the-next-prices-but-leave-a-gap) helped practice by 3.07 points over equal prices but still trailed expert prices by 1.03 points on tune.
* [Discovering an unfamiliar menu](../hypotheses/traced-using-an-unfamiliar-computer.md#the-solver-recovered-the-interface-but-still-needed-search-advice) recovered 100% of input signatures. Learning raised tune solves from 60.82% to 69.07% on that menu, still below 74.57% with expert advice.
* [The old policy can price new calls](../hypotheses/traced-first-prices.md#the-old-policy-predicts-how-to-use-an-unfamiliar-function) ranked the correct unfamiliar call above a same-type peer 80.74% of the time, versus 82.65% with the implementation. [Live search](../hypotheses/traced-first-prices.md#useful-functions-but-little-benefit-from-the-predicted-prices) solved 76.11% versus 76.18% with fixed prices and 76.94% with joint training.
* [Learning when to use a new function](../hypotheses/traced-first-prices.md#call-contexts-account-for-most-of-the-gain) alone brought solves to 76.98% versus 76.42% with frequencies alone. Both use parameters from a joint fit.
* [Independent learners recognizing calls](../hypotheses/traced-first-prices.md#recognizing-a-function-in-an-independent-search-history) recovered 87.59% of exact uses with 4.54% of external probes, but building the local table took 927.60%.
* [Asking about earlier inputs](../hypotheses/traced-first-prices.md#random-old-inputs-beat-the-diversity-rule) cut new local queries to 15.00% plus 240.44% in base calls to rebuild the history. Rewrite reliability reached 99.06% on one draw.
* [Checking proposed uses](../hypotheses/traced-first-prices.md#test-the-proposed-use-before-trusting-a-match) kept 99.56% of changed solutions correct on fresh draws. It took 8.68% of the external panel in queries.
* [Learning on a stranger’s library](../hypotheses/traced-first-prices.md#learning-from-unfamiliar-functions-reaches-the-exact-match-baseline) solved 75.82% versus 75.80% with exact matches, 75.28% with local inventions and 75.29% with fixed prices. The last difference is uncertain.
* [Preferring even use across searches](../hypotheses/traced-first-prices.md#favoring-even-demand-across-searches-did-not-help) solved 76.91% versus 76.94% from pooling. The opposite control reached 77.50% with an uncertain lead.
* [Fresh splits](../hypotheses/traced-first-prices.md#the-split-bonus-behaves-like-independent-noise) solved 77.22% versus 77.20% under independent noise. Giving every pattern one extra use solved 77.42% but lost 0.35 points at 4+.
* [Hiding single-demonstration functions](../hypotheses/traced-retrieving-rare-functions.md#executing-the-rare-functions-made-little-difference) after fitting cost only 0.10 solve points [−0.12, +0.32]. Adding rare calls beat widening with repeated patterns, but neither beat ordinary on 4+.
* [Following the same argument across examples](../hypotheses/traced-roles-across-examples.md#preserving-roles-changes-the-single-input-solves) left multi-input solves flat at 76.73%. Single-input solves fell 0.87 points despite unchanged input features.
* [Learning from exceptions across examples](../hypotheses/learning-from-exceptions-across-examples.md#keeping-the-extremes-loses-longer-solutions) At 200k the minimum and maximum lost 1.83 points on longer solutions. Deduplication alone prevented changes on repeats.
* [Testing which prices depend on one example](../hypotheses/learning-from-exceptions-across-examples.md#sensitivity-does-not-single-out-a-better-operation) At 200k penalizing unstable prices repaired 0.54% and spoiled 0.68% of answers. Leave out this adjustment.
* [Switching fits for selected calls](../hypotheses/traced-roles-across-examples.md#changing-shared-training-explains-the-single-input-loss) located the loss in shared training. Preserving only half the similarity across groups scored 76.91% versus 76.94% with full sharing.
* [Pricing each possible next action](../hypotheses/traced-learning-from-possible-answers.md#targeting-exploration-by-the-hypothetical-update-did-not-help) by its hypothetical update tied 76.94% and cost 0.49 points on 4+. Just matching the entropy reached 77.11%.
* [Rounding the prices](../hypotheses/traced-rounding-search-prices.md#the-direction-of-the-rounding-error-matters-more-than-precision) more finely gave 66.44% versus 66.24% across forward limits. Coarser prices reached 66.51% with 2.26% less search CPU. Keep the original precision.
* [Making harder exercises](../hypotheses/traced-composing-practice-questions.md#making-harder-questions-did-not-improve-the-price-model) left tune unchanged at 64.60% despite the teacher missing 55.09% of the new exercises.
* [Less confidence in easy lessons](../hypotheses/traced-composing-practice-questions.md#less-confident-advice-matched-the-shuffled-lessons-on-tune) reached 66.67% on tune versus 64.60% with the full model.
* [Weaker advice from easy answers](../hypotheses/traced-composing-practice-questions.md#a-smaller-conditional-effect-after-short-practice) gained only 0.34 points [−0.73, +1.39] on excluded sources. Use full advice after deep practice.

</details>

<details>
<summary>Can the solver learn how to call an unfamiliar operation?</summary>

* [Testing each argument](../hypotheses/traced-discovering-signatures.md#varying-each-argument-exposes-accidental-success) raised confirmation of new signatures from 44.62% to 100%.
* [Using one guess](../hypotheses/traced-discovering-signatures.md#one-guess-per-operation-keeps-every-program) matched every program on tune.
* [Learning which inputs to try](../hypotheses/traced-discovering-signatures.md#old-operations-teach-a-short-test-for-new-ones) recovered 99.02% of original signatures with 1.97% of calls. Short inputs did better on inventions.
* [Python functions](../hypotheses/traced-discovering-signatures.md#python-exposes-more-working-inputs-than-declarations) kept the predicted output type in 97.07% of new uses but often hid the original declaration.
* [Old code on new types](../hypotheses/traced-discovering-signatures.md#old-code-on-new-types-shortens-verified-programs) shortened 13.00% and 12.96% of verified Python paths further.
* In [live Python search](../hypotheses/traced-discovering-signatures.md#shorter-demonstrations-did-not-improve-search) those calls displaced as many answers as they gained.

</details>

<details>
<summary>What survives when an operation disappears?</summary>

* [Rewriting after a change of machine](../hypotheses/traced-recovering-operations.md#rewriting-old-answers-recovered-most-of-a-selected-loss) recovered 76.03% of affected solutions and raised tune solves from 56.70% keeping intact answers to 70.79%.
* [Random changes of machine](../hypotheses/traced-recovering-operations.md#migration-after-random-changes-comes-close-to-starting-over) allowed repair of 60.62% of damaged solutions. Rewriting reached 61.75% against 61.97% starting over with 63.30% less CPU after the change, missing the one-point tolerance.
* [Learning from final answers alone](../hypotheses/traced-recovering-operations.md#final-answers-taught-substitutions-useful-inside-other-programs) repaired 51.58% of damaged programs. Reuse beyond demonstrations gained 0.88 points [+0.43, +1.33].
* [Teaching a counterexample](../hypotheses/traced-recovering-operations.md#teaching-a-counterexample-helped-more-than-prioritizing-repairs) increased recovery on new changes from 75.53% to 82.07%. Equal shares were competitive under a tight cap.
* [Keeping repairs callable](../hypotheses/traced-recovering-operations.md#the-most-useful-repairs-remain-callable) raised solves from 63.41% after a fresh start to 66.76%, saving 64.45% CPU and 52.10% elapsed after the change. With earlier search charged the savings were 10.20% and 1.08%.
* [Practicing again after repair](../hypotheses/traced-recovering-operations.md#fresh-practice-with-rebuilt-operations-solves-the-most) reached 65.20% versus 60.29% starting over on fresh changes, saving 16.56% CPU and 5.62% elapsed after the change. Reusing solutions cost less and solved 63.41%. The full prior search exceeds the budget.
* [Only counting unfamiliar wins](../hypotheses/traced-recovering-operations.md#new-combinations-after-rebuilding-and-practicing-again) left a 3.56 point advantage [+2.12, +5.30] over a full restart on those same decisions.
* [Keeping a policy and synthetic tests](../hypotheses/traced-recovering-operations.md#the-policy-and-tests-work-without-the-practice-archive) restored 63.53% solved versus 55.61% dropping broken calls and 63.41% retraining from the archive. The whole package took 96.66% of the space of a policy plus the archive.
* [Choosing examples by rehearsal](../hypotheses/traced-recovering-operations.md#rehearsing-a-loss-teaches-which-examples-to-keep) recovered 69.97% of affected programs versus 62.24% for size-matched random examples. Verification raised storage to 38.77% of the full tests.
* [Public transfer](GUIDE.md#keep-learned-prices-without-keeping-practice-tasks) [reproduces 100% of prices](../hypotheses/traced-recovering-operations.md#the-public-transfer-procedure-reproduces-the-saved-policy).
* [Teaching before any tasks](../hypotheses/traced-recovering-operations.md#a-teacher-without-task-history-improves-the-whole-job) raised solves from 63.41% to 65.69% on randomly restricted machines after charging the teacher. Saved 14.97% CPU and 2.87% elapsed relative to the short restart.
* [Keeping shortcuts after practice](../hypotheses/traced-recovering-operations.md#the-pupil-relies-on-the-shortcuts-it-practised-with) solved 65.69% versus 64.63% for adding them late and 62.82% without. Removing them after practice fell to 61.10% at the same attempt limits.
* [Identifying calls without names](../hypotheses/traced-identifying-a-changed-machine.md#a-few-adaptive-tests-recognize-familiar-behavior) recovered 100% of fresh behavior with 1.95% of exhaustive calls.
* [Challenging the identification](../hypotheses/traced-identifying-a-changed-machine.md#learned-challenges-expose-unfamiliar-operations-on-this-panel) cut false acceptance from 27.40% to 0.00% on unfamiliar stack operations. Old calls were expensive.
* [Composing saved responses](../hypotheses/traced-identifying-a-changed-machine.md#old-response-tables-teach-challenges-on-a-different-machine) reduced false acceptance on Python from 14.90% to 1.54% versus 2.02% with diverse tests. Prefer diversity on stack at 1.37% versus 2.74%.
* [The shared planner](../hypotheses/traced-identifying-a-changed-machine.md#the-shared-planner-reproduces-both-machines) reproduced all queries on both machines. [Try the example](GUIDE.md#recognize-a-call-without-its-name).
* [Moving a solver without operation names](../hypotheses/traced-identifying-a-changed-machine.md#a-learned-policy-survives-the-loss-of-operation-names) kept 99.96% of actions, solving 65.43% versus 65.42% with names. The handles had known input types and came from the old catalog.
* [Binding the calls with the public code](../hypotheses/traced-identifying-a-changed-machine.md#the-public-adapter-reproduces-the-transferred-policies) reproduced 100% of the queries, bindings, repairs and prices. [Try it](GUIDE.md#move-a-stack-policy-when-operations-have-new-names).
* [Checking a new operation](../hypotheses/traced-identifying-a-changed-machine.md#two-checks-recover-the-lost-solves) raised solve rate from 62.08% to 65.44% using 4.08% of the full panel’s calls. The full panel solved 65.41%.
* [Diagnosing a change through callers](../hypotheses/traced-learning-from-caller-tests.md#a-good-fixed-order-recovers-every-changed-binding) restored 100% of affected bindings from pass or fail under the single exchange model. Adaptive selection saved 38.22% of questions over random but only 6.54% over a greedy fixed order.
* The [public transfer learner](GUIDE.md#keep-learned-calls-when-operations-disappear) recovered identical policies.

</details>

<details>
<summary>What can unordered call counts teach?</summary>

* [Anonymous call counts](../hypotheses/traced-learning-from-call-counts.md#an-expensive-lesson-can-lower-total-work) identified 95.25% of calls with no types or connections.
* [Learning a library](../hypotheses/traced-learning-from-call-counts.md#counts-and-answers-can-teach-a-solver) raised solves from 73.75% with prices alone to 75.01% at equal attempts.
* [With types and all costs](../hypotheses/traced-learning-from-call-counts.md#learning-from-profiles-beats-longer-search-at-covered-cost), the library reached 75.26% versus 73.70% with longer fixed search while saving 18.04% CPU and 3.72% elapsed. Keep names and wiring when available (75.74%).
* [Try the learner](GUIDE.md#learn-from-unordered-call-profiles).
* [Grouping similar requests](../hypotheses/traced-learning-from-pooled-calls.md#grouping-similar-requests-preserves-most-of-the-predictive-gain) before counting actions retained 77.43% of the predictive improvement from per-request counts at width 8.
* [Solving with grouped counts](../hypotheses/traced-learning-from-pooled-calls.md#even-division-preserved-most-of-the-solve-gain) kept 78.52% of the solve gain using group means and 90.00% with even division. Both lost over a point at 4+. Keep individual counts when available.
* [Choosing groups from earlier feedback](../hypotheses/traced-learning-from-pooled-calls.md#a-pilot-loses-valuable-neighbors) lost 3.11 points of the predictive improvement retained. Splitting the pool for the pilot cost more than the new information added.
* [Crossing batch totals](../hypotheses/traced-learning-from-pooled-calls.md#overlap-improves-prediction-with-few-exact-assignments) raised retained predictive gain from 80.76% to 87.79% with the same counter storage. Compressed reports cost 196.60% as much.
* [Choosing totals to match the model](../hypotheses/traced-learning-from-pooled-calls.md#choose-groups-for-the-features-the-learner-uses) kept 93.23% of the predictive gain but cost 213.86% of compressed individual bytes. Shuffled questions retained 26.03%.
* [Solving with overlapping totals](../hypotheses/traced-learning-from-pooled-calls.md#overlap-keeps-most-of-the-gain-and-misses-longer-programs) kept 96.30% of the solve gain overall. On 4+ the learner lost 1.45 points to individual counts. Even division was competitive.
* [Solving from feature totals](../hypotheses/traced-learning-from-pooled-calls.md#better-action-predictions-did-not-mean-better-solutions) kept 91.11% of the gain and 96.30% with less counting. Neither kept the loss on longer programs within a point. Better action prediction did not give better search.

</details>

<details>
<summary>How much wiring needs to be known?</summary>

* [Use partial answers immediately](../hypotheses/traced-where-to-spend-the-first-compute.md#uncertain-answers-carry-much-of-the-benefit) and [pick the fewest combinations first](../hypotheses/traced-where-to-spend-the-first-compute.md#the-fewest-remaining-combinations-first). When inputs vary, [include possible input connections](GUIDE.md#choose-a-lesson-from-current-knowledge). This [raised solves at 5% discovery](../hypotheses/traced-where-to-spend-the-first-compute.md#starting-with-narrow-inputs-improves-synthesis) from 69.23% to 74.85% on excluded training sources and saved 14.90% CPU.
* [The earlier 20% rule](../hypotheses/traced-where-to-spend-the-first-compute.md#the-recovery-transfers-but-the-full-cost-advantage-is-uncertain) reached 75.06% versus 73.94% with longer fixed search at covered cost.
* [Counts at two levels](../hypotheses/traced-learning-inside-new-functions.md#totals-can-identify-the-ingredients-of-an-invention) identify the ingredients of missing functions covering 63.69% of their later calls, or 99.58% including simple programs.
* [Requiring nonempty functions](../hypotheses/traced-learning-inside-new-functions.md#reasoning-across-batches-adds-little) gave 64.80%.
* [Assembling the code](../hypotheses/traced-learning-inside-new-functions.md#whole-answers-identify-the-code-inside-a-new-function) recovered 73.33% of later calls to inventions versus 8.92% from ingredients alone. Giving signatures raised coverage to 89.00%.
* [Tying arguments](../hypotheses/traced-learning-inside-new-functions.md#identifying-two-arguments-can-recover-a-missing-function) reached 89.00% without signatures but misidentified some unused primitives.
* [Deployment](../hypotheses/traced-learning-inside-new-functions.md#much-of-the-solve-gain-is-still-missing) gave 74.75% vs 74.17% with ingredient votes, retaining 42.35% of the gain with complete definitions.
* [Missing trees](../hypotheses/traced-learning-inside-new-functions.md#many-losses-involve-a-function-with-just-two-possible-meanings) appeared in 56.41% of complete-library wins.
* [Splitting the votes](../hypotheses/traced-learning-inside-new-functions.md#keeping-uncertain-functions-recovers-most-of-the-gap) raised solves to 75.27%. Drawing just one worked as well (75.35%).
* [Probing these definitions](../hypotheses/traced-learning-inside-new-functions.md#different-code-often-agrees-where-it-is-used) revealed extra arguments callers used.
* [Allowing new arguments](../hypotheses/traced-generalizing-arguments.md#a-literal-can-become-a-useful-second-argument) shortened 6.17% of correct answers, chiefly by varying literals.
* [During search](../hypotheses/traced-generalizing-arguments.md#the-generalizations-find-wins-and-disturb-other-answers) this gained an uncertain 0.10 points with 8.49% higher deployment CPU. Keep the original learner.
* [At covered cost](../hypotheses/traced-learning-inside-new-functions.md#even-the-function-definitions-can-be-learned-at-covered-cost) reconstruction reached 75.35% vs 73.70% fixed, with an uncertain lead over 74.62% using the ingredients alone.
* [Infer ingredients from batch totals](GUIDE.md#identify-operations-from-batch-totals).

</details>

<details>
<summary>How much does the learner need to observe?</summary>

* [Watching every step](../hypotheses/traced-recognizing-computations.md#unnamed-demonstrations-can-teach-the-search-order) retained 94.44% of the solve gain from names.
* [Hiding one intermediate](../hypotheses/traced-learning-coupled-choices.md#most-of-the-solve-gain-survives-hiding-the-middle-value) retained 91.11%.
* [Checking examples in stages](../hypotheses/traced-learning-coupled-choices.md#each-example-makes-the-next-cheaper-to-check) cut inference CPU by 33.63%.
* [Hiding all intermediates](../hypotheses/traced-learning-coupled-choices.md#almost-the-whole-solve-gain-survives-hiding-the-computation) retained 97.78% with the typed wiring given, at 44.95% more total CPU than names. Keep names when available.

</details>

<details>
<summary>Can final answers teach many shared functions?</summary>

* With stable anonymous IDs and known wiring, [revisiting callers](../hypotheses/traced-learning-shared-choices.md#ambiguous-calls-together-recover-whole-programs) recovered 87.16% of whole programs. Even training only with ambiguous calls gave 71.95%.
* [Passing the remaining choices forward](../hypotheses/traced-learning-shared-choices.md#earlier-calls-remove-nearly-all-of-the-matching-work) saved 98.45% CPU versus matching independently.
* [Forgetting a caller once every combination fits](../hypotheses/traced-learning-shared-choices.md#forget-callers-that-admit-all-remaining-choices) cut peak stored edges by 76.42% while preserving every menu.
* [Run the standalone Python learner](GUIDE.md#learn-shared-functions-from-final-answers).
* [Using recovered functions without hints at deployment](../hypotheses/traced-learning-shared-choices.md#recovered-functions-can-teach-a-solver-without-hints-at-deployment) raised solves from 70.34% to 72.77%, or 73.79% with a library.
* [Selective additional examples](../hypotheses/traced-learning-shared-choices.md#more-examples-help-recovery-more-than-synthesis) recovered 94.03% of programs, but their library at 74.18% still trails names at 75.74%.
* [Learning from unreliable callers](../hypotheses/learning-from-unreliable-callers.md#other-callers-prevent-a-mistaken-commitment-from-spreading) Soft evidence recovered 89.84% of whole programs using noisy multi-call lessons vs 82.75% with hard commitments and 89.22% counting supporters.
* [Comparing guesses at equal coverage](../hypotheses/learning-from-unreliable-callers.md#a-simple-vote-recovers-more-when-every-program-needs-a-guess) At 90% program coverage the soft rule reached 97.15% vs 95.80% for weighted votes. With every guess required, the votes recovered more.
* [Reconsidering one function at a time](../hypotheses/learning-from-unreliable-callers.md#reconsidering-one-function-at-a-time-repairs-most-clear-mistakes) Fixing all other guesses improved whole program recovery from 90.34% to 94.14% with fresh tests on multi-operation lessons.
* [Checking each guess on new lessons](../hypotheses/learning-from-unreliable-callers.md#one-revision-works-on-new-lessons-at-a-quarter-of-the-matching-work) At 25.07% of full matching applications, revising plain votes once recovered 92.00% vs 88.11% on multi-operation lessons. Ties depend on the menu.
* [Testing one replacement on the costly lessons](../hypotheses/learning-from-unreliable-callers.md#try-one-change-when-full-matching-costs-too-much) On multi-operation lessons short matching and one change recovered 93.13% vs 92.00% with 36.62% of the applications.
* [Timing the learner from raw examples](../hypotheses/learning-from-unreliable-callers.md#full-learning-costs-less-with-a-short-initial-search) Including simple lessons, short matching plus changes cut CPU by 57.77% and elapsed by 57.75% with recovery up from 93.39% to 95.20%.
* [Repeated changes with no initial matching](../hypotheses/learning-from-unreliable-callers.md#repeated-corrections-can-replace-the-initial-search) Repeated changes alone recovered 94.25% on multi-operation lessons vs 93.13% with short matching and one change. This used 26.77% of its applications.
* [Teaching search from one desired pair](../hypotheses/learning-from-unreliable-callers.md#better-guesses-help-solve-new-requests) Revision raised solves from 73.71% to 74.80% at 100k on excluded training sources. This retained 84.15% of the gain from verified programs.
* [Time saved by repeating changes](../hypotheses/learning-from-unreliable-callers.md#dropping-the-initial-search-saves-another-61-on-all-lessons) With all lessons, skipping initial matching saved 61.04% CPU and 61.03% elapsed against short matching and one revision.
* [One desired example at full cost](../hypotheses/learning-from-unreliable-callers.md#at-full-cost-the-clearest-benefit-is-fewer-wrong-answers) Solves reached 74.70% vs 73.70% with longer search, an uncertain gain. Wrong answers fell from 20.12% to 18.12%, CPU by 21.46% and elapsed by 8.25%.
* [Reinvesting after imperfect practice](../hypotheses/learning-from-unreliable-callers.md#repeated-corrections-beat-longer-search-after-reinvesting-the-savings) With 150k deployment the one-pair learner reached 75.34% vs 73.70% with 650k fixed search at 14.51% less CPU and 1.59% less elapsed.
* [Learn functions from noisy Python tests](GUIDE.md#learn-functions-from-noisy-python-tests) by changing one choice at a time. The learner tracks branches used only during a trial too.
* [Recover Python functions through pass or fail](../hypotheses/learning-shared-functions-from-tests.md#opaque-python-tests-can-teach-the-functions-inside-them) With 53.78% of multi-call programs wrong on their new example, repeated changes raised identification from 45.28% to 73.38% on other inputs.
* [Check only changes suggested by failures](../hypotheses/learning-shared-functions-from-tests.md#passing-tests-can-veto-changes-without-considering-all-proposals) Saved 41.93% of applications on clean multi-call lessons, 16.15% on noisy ones, with identical decisions.
* [Share calls between Python tests](../hypotheses/learning-shared-functions-from-tests.md#sharing-candidate-results-pays-off-when-lessons-conflict) Combining both shortcuts saved 18.42% elapsed on clean lessons and 27.29% on unreliable ones.
* [Learning through branches](../hypotheses/learning-shared-functions-from-tests.md#one-implementation-can-teach-two-roles-in-a-loop) Shared noisy Python tests reached 91.52% on numbers and 91.08% on text across unseen caller combinations. The same implementation was correct in both roles by construction.
* [Learning which names to specialize](../hypotheses/learning-shared-functions-from-tests.md#a-small-penalty-for-specialization-works-when-some-functions-change) Charging one passing test per split reached 94.95% on numbers and 94.47% on text with a 25% chance of change, beating both fixed rules. Separating wins under complete change.
* [Reusing earlier implementations](../hypotheses/learning-shared-functions-from-tests.md#starting-from-the-earlier-language-beats-charging-per-split) On stack programs with a simulated change, starting from earlier choices reached 90.32% whole-program recovery vs 89.52% paying a test per split.
* [Sharing to break ties](../hypotheses/learning-shared-functions-from-tests.md#reuse-breaks-ties-across-domains) Preferring common code among equal scores improved all three mixed settings. Stack recovery reached 90.75% vs 90.32% for the warm start, using 11.04% more calls.
* [Simple tests first](../hypotheses/learning-shared-functions-from-tests.md#starting-from-simple-tests-saves-work-and-loses-some-programs) Starting with single-name tests saved 28.32% of calls for the tie rule but lost 0.93 points on the primary mix. Sparse later evidence gained 1.17.
* [Paired Python function learner](../hypotheses/learning-shared-functions-from-tests.md#public-paired-inference-reproduces-every-choice) The [public example](GUIDE.md#learn-functions-from-noisy-python-tests) allows roles to specialize. Decisions and work matched throughout the mixed Python checks.
* [Remember choices after discarding tests](../hypotheses/learning-which-changes-to-remember.md#a-margin-beats-the-full-table-on-unreliable-tests) On unreliable lessons one margin per name recovered 69.84% vs 57.93% for choices and 69.00% storing every edit score. Keeping all tests reached 73.38% with refits.
* [Replay tests of uncertain functions](../hypotheses/learning-which-changes-to-remember.md#replaying-tests-of-uncertain-functions-improves-recovery) On unreliable tests the top batch of uncertain pairs recovered 71.99% vs 69.82% with random replay and 70.55% with the newest batch.
* [Repeat selective replay on fresh observations](../hypotheses/learning-which-changes-to-remember.md#replay-gains-repeat-but-the-credit-for-uncertainty-does-not) The pair rule recovered 72.24% vs 70.86% with random replay, but shuffling margins within signatures reached 72.23%.
* [Transfer replay to stack programs](../hypotheses/learning-which-changes-to-remember.md#on-stack-programs-replaying-tests-of-individual-functions-matches-keeping-all-tests) Summing individual uncertainty reached 95.46% recovery with 17.49% of saved evidence. Keeping all tests and updating affected ones matched it with fewer calls.
* [Use the public Python learner](../hypotheses/learning-which-changes-to-remember.md#the-public-python-learner-reproduces-the-stored-choices-and-work) [Bounded replay](GUIDE.md#learn-functions-from-noisy-python-tests) reproduced every saved choice and call count on the original and fresh streams.
* [Separate memory for replay and price training](../hypotheses/learning-which-changes-to-remember.md#a-good-memory-for-testing-is-a-poor-sample-for-teaching-search) Replaying uncertain tests reached 74.79% solves when the full archive taught search. Using only the replayed tests for both decisions fell to 69.78% vs 69.80% fixed.
* [Fit before assigning meanings](../hypotheses/learning-a-plan-before-its-functions.md#better-functions-improve-a-frozen-search-policy) Better guesses raised solves from 72.51% to 74.81% without changing the policy. Signed bytes gave 74.75% but took 120.68% of the compressed data size.
* [Paying for a frozen policy](../hypotheses/learning-a-plan-before-its-functions.md#the-frozen-policy-beats-longer-search-on-the-full-bill) With practice, masking and learning included, the frozen policy solved 75.03% vs 73.70% for longer fixed search. Refitting gave 75.06%.
* [Three bits per weight](../hypotheses/learning-a-plan-before-its-functions.md#three-bits-per-weight-save-a-third-of-the-compressed-archive) Correcting rounding errors kept 74.73% vs 74.81% with 66.83% of the compact archive. Plain four bits reached 74.79% at 77.09%.
* [Public symbolic planner](../hypotheses/learning-a-plan-before-its-functions.md#the-public-planner-reproduces-both-complete-and-partial-assignments) The [runnable example](GUIDE.md#learn-a-planner-before-identifying-the-calls) uses the same public code that matched all templates and prices. Its corrected three-bit encoding used 67.44% of archive bytes.
* [Which functions to ask about](../hypotheses/learning-a-plan-before-its-functions.md#a-plan-can-tell-the-learner-which-names-to-ask-about) Request-specific priorities reached 72.58% vs 69.41% with a fixed list while asking about 12.53% of names. See the cumulative cost before applying this to a stream.
* [Keep replies across requests](../hypotheses/learning-what-to-ask-once.md#remembering-replies-narrows-the-advantage-of-choosing-questions) Using demand solved 72.37% vs 71.67% for the fixed prior with 11.11% fewer replies. The gain is uncertain. Modeling calls inside templates still helped.
* [Learn names from callers on demand](../hypotheses/learning-what-to-ask-once.md#demand-per-cost-learns-useful-names-early) With 8.55% of full identification work the policy recovered every call for 64.78% of earlier solutions vs 55.52% by prior. Most of the gain was early.
* [Recheck leading implementations](../hypotheses/learning-what-to-ask-once.md#concentrating-tests-on-leaders-improves-identification) before committing. Confirmation reached 79.39% complete identification on stack with 32.97% fewer applications.
* [Testing ordinary Python functions](../hypotheses/learning-what-to-ask-once.md#learning-on-demand-transfers-to-python-functions) Predicting demand per cost improved identification from 17.85% to 24.45% on noisy tests and 50.18% to 66.39% on clean ones.
* [Checking Python guesses twice](../hypotheses/learning-what-to-ask-once.md#confirmation-costs-too-much-coverage-in-python) lost 5.67 points on noisy lessons at 64 applications. Coverage fell from 30.24% to 22.84%.
* [Spend the typed calls on search](../hypotheses/learning-what-to-ask-once.md#spending-the-calls-on-python-search-beats-learning-names) with prices learned from anonymous operations. At 256, signatures alone beat reserving 64 for identification by 1.56 points with noisy teaching.
* [Predict the total use of an interface](../hypotheses/learning-which-type-of-call.md#predicting-the-totals-qualifies-on-short-stack-search-alone) for a 1.03-point gain at 10k on stack tune and a tie at 175k. In Python, the gain depends on the teacher.
* [Check the forecast on excluded sources](../hypotheses/learning-which-type-of-call.md#separate-type-forecasts-lose-on-excluded-stack-sources) before adoption. It loses 0.49 points at 10k and 0.83 at 175k. Keep the ordinary model.
* [Solving with functions learned on demand](../hypotheses/learning-what-to-ask-once.md#learning-the-requested-functions-helps-search-early) Predicted use per cost gained 0.70 points at 100k and 1.53 at 10k vs the prior. [The public learner](GUIDE.md#learn-the-functions-a-request-is-likely-to-use) reproduced every choice and call bill in Python.
* [Solving with confirmed guesses](../hypotheses/learning-what-to-ask-once.md#confirming-guessed-functions-improves-search-on-the-stack) rose from 70.99% to 72.82% on excluded stack requests at 100k. Attempts fell 5.96% and VM executions 7.74%.
* [Repeat the tests with the public learner](../hypotheses/learning-what-to-ask-once.md#public-confirmation-matches-both-languages) for 100% agreement in both languages. Use `confirm=True` on the stack.
* [Use tentative answers without teaching them](../hypotheses/learning-what-to-ask-once.md#using-tentative-guesses-helps-a-little-on-both-machines) for a 0.79-point gain in stack identification. This recovers only part of the loss on Python.
* [Test combinations only after solo tests](../hypotheses/learning-what-to-ask-once.md#joint-tests-help-little-even-with-the-unused-calls) for a small 0.12-point gain. Early joint tests lost 2.88 points.
* [Give tied choices a share of search](../hypotheses/learning-to-use-uncertain-functions.md#even-a-tied-vote-improves-stack-synthesis) to improve 100k solves from 72.82% to 73.34% with 4.27% fewer executions.
* [Use the public planner with ties](../hypotheses/learning-to-use-uncertain-functions.md#the-public-planner-reproduces-every-vote-and-price) for 100% agreement on votes, prices, menus and application bills.
* [Carry unused Python calls forward](../hypotheses/learning-to-use-uncertain-functions.md#carry-spare-python-calls-into-search) to improve noisy solves from 36.70% to 38.90% by using more of the allowance. Buying tests gave no further gain.
* [Learn from calls in earlier answers](../hypotheses/learning-names-from-its-own-solutions.md#native-frequencies-improve-python-search-without-buying-more-tests) to improve Python from 36.70% to 37.61% with slightly less search. Translating names more accurately added no clear gain.
* [Learn names from ungraded answers](../hypotheses/learning-names-from-its-own-solutions.md#anonymous-stack-forecasts-can-learn-from-their-own-answers) on the stack to reach 68.03% at 100k versus 63.63% frozen and 69.80% with fixed prices. Forecasts added 1.12 points over counting.
* [Transfer a change in forecast](../hypotheses/learning-names-from-its-own-solutions.md#keep-the-local-solver-and-transfer-a-change-in-forecast) to the original stack solver. At 100k it gained 1.22 points with 5.72% fewer executions, but wrong answers exceeded the limit at 10k.
* [Learn from a Python policy on stack](../hypotheses/learning-to-use-a-foreign-policy.md#advice-from-python-helps-short-stack-searches) without shared operations. On shuffled streams at 10k, solves gained 1.19 points and wrong answers rose 0.85. The gain at 100k is uncertain.
* [Match forecast concentration](../hypotheses/learning-to-use-a-foreign-policy.md#consistent-random-rankings-compete-with-learned-rankings) to separate learned rankings from a consistent map. At 100k the learned rankings gained an uncertain 0.05 points over a random projection.
* [Weight Python answers by stack agreement](../hypotheses/learning-by-agreement-between-forecasts.md#stronger-prediction-loses-to-counting-on-python) Summing similarities gave 35.59% solved versus 35.85% by counting. An average using scrambled rankings gave 36.38%.
* [Transfer by forecast agreement](../hypotheses/learning-by-agreement-between-forecasts.md#similar-python-forecasts-improve-stack-search) At 100k, agreement among Python forecasts gave 70.82% versus 69.80% with fixed prices and 4.07% fewer executions. At 10k wrong answers rose 0.54 points. A one-bit memory nearly matched counts on Python.
* [Paying for forecast agreement](../hypotheses/learning-by-agreement-between-forecasts.md#the-transfer-advantage-narrows-when-fixed-search-gets-the-time-back) With enough time for a pretrained donor, fixed search at 125k solved 70.34% versus 70.82% with transfer. The gain is uncertain.
* [Learning from nearby requests](../hypotheses/learning-by-agreement-between-forecasts.md#the-trained-solver-benefits-mainly-on-nearby-related-requests) A trained policy reached 78.03% against 77.20% when related requests stayed together but only 77.35% after shuffling. Correcting for expected use lost 0.10 points on shuffled requests.
* [A ready donor under a fixed budget](../hypotheses/learning-by-agreement-between-forecasts.md#a-ready-donor-improves-the-overall-score-at-the-original-time-budget) The public update with an existing Python policy reached 70.51% vs fixed 69.80%, saving 6.29% CPU and 3.80% elapsed on training exclusions. Longer solves fell 0.07 points. Refitting erased the clear gain.
* [Restricting memory to identical inputs](../hypotheses/learning-by-agreement-between-forecasts.md#shared-inputs-explain-only-part-of-the-gain) Restricting the 175k trained policy to its earlier submissions on the same inputs saved 2.13% in executions. The gain after shuffling was 0.19 points [−0.05, +0.51].
* [Matching forecasts to particular solutions](../hypotheses/learning-by-agreement-between-forecasts.md#the-link-to-a-particular-solution-carries-information) At 90k matching gained 0.97 points over replacing similarities with their mean and 1.97 over permuting them. Both intervals exclude zero.
* [Transfer without repeated sources](../hypotheses/learning-by-agreement-between-forecasts.md#removing-repeated-sources-preserves-the-estimate-with-wider-uncertainty) With no repeated sources, transfer gained 1.15 points over fixed 90k. The 0.68 point gain over fixed 100k remains uncertain.
* [Forecasts versus local features](../hypotheses/learning-by-agreement-between-forecasts.md#the-learned-forecast-beats-signed-relation-features) Standardizing local features gave 70.00% against 70.51% with a trained Python forecast. The 0.51 point gap [0.03, 1.05] is on reused training requests.
* [Reverse the transfer](../hypotheses/learning-to-use-a-foreign-policy.md#counting-local-python-calls-beats-advice-from-the-stack) on Python. Stack advice gained 1.38 points over equal prices and lost 0.90 points to local counts.
* [Remove the donor](../hypotheses/learning-from-search-with-random-features.md#random-features-alone-do-not-reliably-improve-on-counts) and use a random map. Independent 100k calls became 41.76% more predictable with counts and context, but solves gained 0.08 points.
* [Correct a prediction after each submission](../hypotheses/learning-to-correct-action-memory.md#small-corrections-help-short-stack-search-but-increase-wrong-answers) with a matrix update. A small step gained 1.22 points at 10k and saved 8.88% of executions but increased wrong answers by 0.68 points.
* [Use verified calls during practice](../hypotheses/learning-to-correct-action-memory.md#more-verified-practice-successes-fail-to-improve-the-student) to gain 0.58 points on practice but lose 1.72 points on training tune. Keep ordinary practice.
* [Separate the effects of changing teachers](../hypotheses/learning-what-makes-a-good-teacher.md#changing-the-library-has-the-most-consistent-cost) on training tune. The new library alone cost 0.70 points on average across changes to practice.
* [Separate new functions from new prices](../hypotheses/learning-what-makes-a-good-teacher.md#changing-the-price-of-old-actions-explains-most-of-the-loss) Shared prices explained 73.17% of the mean training tune loss from changing the library. On longer programs the replacements cost more.
* [Credit overlapping functions](../hypotheses/learning-from-overlapping-solutions.md#more-stable-prices-fail-to-improve-the-solver) Counting all matches and parts lowered shared price changes from 20.77% to 6.03% but lost 2.06 points for the ordinary teacher.
* [Select functions by predicted use](../hypotheses/traced-conditional-library.md#a-quarter-of-the-library-covers-most-successful-paths) The predicted top 25% covered 95.29% of visible successful call paths on training tune. Mean executions only fell 2.89%.
* [Grow the library at fixed active capacity](../hypotheses/traced-conditional-library.md#a-fixed-small-selection-limits-the-value-of-a-larger-library) More memory lost 0.63 points with 24 calls active and gained an uncertain 0.86 with 96 active, averaged over training teachers.
* [Choose the limit by uncertainty](../hypotheses/traced-conditional-library.md#a-fixed-limit-captures-most-of-the-benefit) Covering 90% of predicted use beat shuffled limits by 0.63 points but a fixed limit by only 0.06.
* [Try a small language first](../hypotheses/traced-nested-languages.md#the-short-search-accepts-too-many-mistakes) Early acceptance saved 11.97% of executions but lost 1.72 solve points in the mean.
* [Check which answers survive longer search](../hypotheses/traced-nested-languages.md#stable-early-answers-leave-little-work-to-save) All early direct answers survived with the full vocabulary, but stopping there saved little. The formula route had more remaining work.
* [Estimate the value of early specialists](../hypotheses/traced-finding-an-output-transformation.md#early-decomposition-has-more-promise-than-an-early-formula) On excluded sources the early inferred answers gained 0.19 points if available for free. Restarting would cost 13.73% more search CPU.
* [Ask a specialist without restarting](../hypotheses/traced-finding-an-output-transformation.md#pausing-for-a-subquestion-recovers-some-answers) The live inferred question gained 0.24 points on exclusions but missed the cost screen. Taking either type of answer traded solves for speed.
* [Restrict early formulas](../hypotheses/traced-finding-an-output-transformation.md#a-formula-using-one-computed-value-passes-the-training-screen) On excluded training sources a 1k list question followed by a formula using one computed value gained 0.29 points with 5.42% fewer executions. The predictor learned on backward answers fell short.
* [Test early completion on reused dev](../hypotheses/traced-finding-an-output-transformation.md#early-completion-trades-away-solves-on-reused-dev) The public option reproduced all programs on training exclusions. It dropped dev from 67.83% to 67.33% with 1.98% less whole-job CPU. Leave it off.
* [Change practice on fixed requests](../hypotheses/traced-finding-an-output-transformation.md#different-practice-on-identical-requests) Matching the length mix left a gain of 0.21 points on exclusions. On identical tune requests early completion changed no solve decisions under any fit.
* [Pricing the parts of a function](../hypotheses/traced-pricing-dependencies.md#the-same-credit-loses-ground-when-every-operation-is-known) Sharing predictions with the components dropped ordinary 175k tune from 77.32% to 76.29%. Use those predictions to request bindings only.

</details>

<details>
<summary>Can related requests help one another?</summary>

* [Changing the names](../hypotheses/traced-learning-when-values-are-names.md#renaming-elements-helps-on-a-narrow-set-of-mistakes) of list elements caught some accidental fits. Selection gained 0.24 points.
* [Adding renamed examples](../hypotheses/traced-learning-when-values-are-names.md#changing-the-examples-costs-more-answers-than-it-adds) offers at most 0.68 more points across the tested variants. Keep the original constraints.
* [Sharing a final step](../hypotheses/traced-reusing-answers.md#sharing-an-earlier-answer-repairs-more-than-it-breaks) with a cheaper donor raised replay from 76.38% to 77.11% and reduced mistakes.
* [With matching and verification](../hypotheses/traced-reusing-answers.md#earlier-answers-also-help-at-covered-cost) the lead over longer independent search was 0.58 points [0.14, 1.07].
* [On reused dev](../hypotheses/traced-reusing-answers.md#sharing-misses-the-target-on-traced-dev) the batch reached 66.83% vs 66.67% at covered cost. Keep independent search.
* [Independent goals on the same typed input](../hypotheses/traced-reusing-answers.md#matching-inputs-alone-does-little-on-typed-lists) gained little from a peer.
* [Dropping unread arguments](../hypotheses/traced-reusing-answers.md#matching-fewer-columns-adds-little-on-excluded-sources) gained an uncertain 0.15 points over matching whole tables on excluded sources.
* [Explaining intermediate values](../hypotheses/traced-explaining-intermediates.md#scoring-each-part-separately-changes-the-answer-more-often-than-the-outcome) lowered selection accuracy from 75.69% to 75.40% on excluded training sources.
* [Inferring teaching intent](../hypotheses/traced-teaching-intent.md#original-examples-rarely-look-more-deliberate-than-their-neighbors) gained 0.10 points and lost on tune.
* [With a deliberate teacher](../hypotheses/traced-teaching-intent.md#some-teaching-intent-transfers-without-sharing-the-same-mistakes) a pupil recognized 55.15% of otherwise ambiguous choices against 50% chance using a different model of mistakes. Keep that protocol separate from ordinary solving.
* [Learning a preference by hiding examples](../hypotheses/traced-behavioural-evidence.md#hiding-examples-teaches-a-preference-that-loses-on-ordinary-questions) gained 0.52 points on new exercises but lost 0.49 on ordinary excluded questions.
* [Holding the solver fixed](../hypotheses/traced-behavioural-evidence.md#learned-prices-and-a-final-preference-can-help-together) gives +0.54 points under learned prices at 10k, before extra work.
* [Adding or changing a call](../hypotheses/traced-alternative-fragments.md#adding-a-missing-operation-exposes-more-possible-repairs) could fix 5.31% of requests, or spoil 53.73%. Only a chooser with access to grades could attain the ceiling. Focus on cheap substitutions before allowing growth.
* [Learning to select a repair](../hypotheses/traced-alternative-fragments.md#a-judge-of-single-edits-barely-changes-the-solve-rate) moved 76.57% to 76.67% on excluded sources. The interval crosses zero. The judge learned from edits to earlier submissions. Allowing growth yielded 76.38%.
* [Comparing behavior after an edit](../hypotheses/traced-alternative-fragments.md#seeing-a-disagreement-still-leaves-the-choice-unresolved) revealed 74.19% of possible cheap repairs but reached 76.52% versus 76.57% for leaving the program alone. Keep the original.
* [Using an edit as a lesson](../hypotheses/traced-alternative-fragments.md#more-verified-repairs-improve-practice-but-not-transfer) raised practice coverage from 70.04% to 74.09%. Excluded solves moved from 76.94% to 76.91% and 4+ from 63.97% to 63.27%. Keep ordinary practice.
* [Learning which substitutions recur](../hypotheses/traced-alternative-fragments.md#most-useful-substitutions-have-no-earlier-direct-comparison) reached 76.91% with a weight per pair versus 76.96% with separate scores. At 4+ the short search had 0.00% possible repairs from previously compared pairs.
* [Paying for reranking](../hypotheses/traced-behavioural-evidence.md#a-larger-first-search-wins-at-lower-cost) lost 2.48 points to a longer first search that used 21.06% less CPU.

</details>

<details>
<summary>Can failures still teach useful operations?</summary>

* [Repair on dev](../hypotheses/traced-learning-from-partial-solutions.md#the-solve-gain-on-dev-is-uncertain) reached 61.17% vs 60.67% at 12.5k. Keep it optional.
* [Predicting intermediate values](../hypotheses/traced-predicting-new-examples.md#the-predictor-survives-balancing-but-a-compact-imitation-loses-the-gain) worked before all candidates agreed, but [cheaper matching](../hypotheses/traced-predicting-new-examples.md#the-question-alone-teaches-a-competitive-matcher) learned as much from the questions.
* [Generating sequences recurrently](../hypotheses/traced-learning-a-recurrence.md#extra-answers-ignored-the-previous-state) added no correct answers that needed the new state.
* [A 10% reserve](../hypotheses/traced-solving-inferred-questions.md#a-small-reserve-pays-on-excluded-sources) reached 76.38% vs 75.74% at covered cost.
* [On dev](../hypotheses/traced-solving-inferred-questions.md#the-dev-gain-from-a-second-question-is-uncertain) 66.33% vs 65.83% was uncertain. Keep it optional.
* [Separate components](../hypotheses/traced-factorizing-answers.md#fixed-components-help-more-on-tune-than-on-excluded-sources) could add at most 0.15 points on blanks.
* [Learning exceptions](../hypotheses/traced-combining-partial-solutions.md#label-only-the-choices-that-matter) recovered 0.39% on excluded sources and 0.00% on tune.
* [At covered cost](../hypotheses/traced-combining-partial-solutions.md#conditional-search-falls-just-short-at-covered-cost) the extra 0.244 points missed the screen.
* [Confidence on parts](../hypotheses/traced-combining-partial-solutions.md#confidence-on-whole-answers-misses-useful-repairs) failed to pick repairs.
* [New splits](../hypotheses/traced-combining-partial-solutions.md#new-splits-rarely-produce-new-answers) uniquely added at most 0.05 points.
* [Fitting totals](../hypotheses/traced-learning-from-totals.md#a-sum-of-squared-differences-is-recoverable-but-rare) recovered a rule for aligned items, but only 0.39% of requests were eligible.
* [Moving items](../hypotheses/traced-solving-inferred-questions.md#moving-items-rarely-explains-another-blank) had repeated evidence on at most another 0.24% of requests left blank.
* [Overruling a fit](../hypotheses/traced-finding-an-output-transformation.md#keep-existing-answers-when-a-simple-formula-also-fits) offers 0.00 points even with perfect choice on tune.
* [Cycles on sparse answers](../hypotheses/traced-finding-an-output-transformation.md#sparse-examples-give-little-evidence-for-a-cycle) add 0.05 points after indexed search, entirely from taking absolute values.
* [A threshold correction](../hypotheses/traced-learning-a-residual.md#a-single-correction-rarely-recovers-a-missing-answer) added 0.05 points with raw inputs.
* [Contrasting successful and plausible programs](../hypotheses/traced-learning-from-plausibility.md#guidance-loses-at-the-shorter-budget) lost at 25k and tied simple sharpening at 100k on tune. Keep the verified policy.

</details>

<details>
<summary>When does fitting a formula help?</summary>

* [Fitting a final transformation](../hypotheses/traced-finding-an-output-transformation.md#most-of-the-gain-in-changing-units-is-available-from-raw-inputs) added 0.15 points to the indexed solver before costs.
* [Matching proportional remainders](../hypotheses/traced-finding-an-output-transformation.md#combining-columns-finds-correct-answers-and-more-mistakes) raised this to 0.63 points, adding 1.36 points of wrong answers.
* [Limiting the price](../hypotheses/traced-finding-an-output-transformation.md#limiting-the-price-of-a-pair-works-as-well-as-refitting-without-each-example) left a 0.49 point gain with 0.19 more wrong.
* [Charging for the fit](../hypotheses/traced-finding-an-output-transformation.md#a-cheap-final-formula-beats-longer-search-on-excluded-sources) leaves 76.86% against 76.47% with a 10% reserve.
* [On reused dev](../hypotheses/traced-finding-an-output-transformation.md#the-formula-adds-half-a-point-on-reused-traced-dev-with-an-uncertain-gain) it achieved 66.83% vs 66.33%, +0.50 points [0.00, 1.15].
* [The public replay](../hypotheses/traced-finding-an-output-transformation.md#public-replay-and-the-cost-of-five-percent-more-search) ties on cost at 100k, but with 5% more attempts the control reaches 66.67% and leads on 4+. Keep `--affine` optional.
* [Fitting three features](../hypotheses/traced-finding-an-output-transformation.md#a-third-feature-mostly-adds-wrong-answers) added 0.05 points with 0.24 more wrong.
* [Most short-search gains](../hypotheses/traced-finding-an-output-transformation.md#most-early-gains-move-into-the-search-itself) are recovered without a formula at 400k.
* [Learning prices and functions](../hypotheses/traced-finding-an-output-transformation.md#learning-beats-spending-the-training-cost-on-search) at 100k reached 76.86% vs prices alone 75.60% and fixed search 75.40% after paying for learning.
* [On reused dev](../hypotheses/traced-finding-an-output-transformation.md#prices-alone-tie-the-full-learner-on-reused-dev) both learners reached 66.83%, fixed reached 65.67% at 500k. Keep prices alone as a control.

</details>

<details>
<summary>What should become a function?</summary>

* [Varied arguments](../hypotheses/traced-choosing-composable-functions.md#extra-compression-mainly-helped-where-both-policies-succeeded) improved compression of unfamiliar trees from 9.11% to 10.21% but solved stayed at 75.74% at 100k.
* [Reconstructing functions](../hypotheses/traced-keeping-new-functions.md#a-learner-can-reconstruct-two-fifths-of-the-incoming-functions) from the existing library worked on 40.63%, including 5.90% that needed earlier inventions.
* [Removing predictable calls](../hypotheses/traced-keeping-new-functions.md#predictable-functions-still-deserve-shortcuts) left 76.33% vs 77.20% with the same number of top-ranked calls.
* [Learning with all labels and keeping the top half](../hypotheses/traced-training-with-extra-functions.md#half-the-calls-and-all-the-training-labels-pass-the-screen) reached 77.50% vs 77.06% training at half size and 76.86% full.
* [With total costs covered](../hypotheses/traced-training-with-extra-functions.md#the-smaller-menu-leads-at-covered-cost-with-an-uncertain-gain) gains were 0.29 points [−0.34, 0.93] vs direct half and 0.54 [0.00, 1.07] vs full. Keep `--library-prefix` optional.
* [Pricing one more step](../hypotheses/traced-training-with-extra-functions.md#a-fee-from-typical-program-length-beats-the-joint-end-label-on-the-smaller-library) with a joint label missed. A fee from mean length reached 77.64% vs 77.06% on the smaller library.
* [On training tune](../hypotheses/traced-training-with-extra-functions.md#the-length-fee-ties-a-preset-on-training-tune) empirical, fixed and zero fees tied at 76.29% at 100k. Leave fees unchanged.

</details>

<details>
<summary>Can a learned strategy travel?</summary>

* [Protecting every past use](../hypotheses/traced-learning-action-conditions.md#a-perfect-record-on-past-uses-is-weak-evidence) still penalized 24.53% of unseen uses.
* [Averaging consistent conditions](../hypotheses/traced-learning-action-conditions.md#averaging-the-rules-recovers-a-small-improvement) reduced action loss 0.20%.
* [Successive corrections](../hypotheses/traced-learning-action-conditions.md#four-steps-help-a-little-and-too-many-hurt) reached 0.37%. Keep the original fit.
* [Live cost adjustment](../hypotheses/traced-compute-allocation.md#the-live-typed-learner-does-not-clear-both-controls) lost to a matched mixture on the original typed goals. On changed goals it tied a fixed limit using nearly identical CPU.
* [Transferring a feature basis](../hypotheses/traced-learning-a-basis.md#better-forecasts-did-not-transfer-to-live-search) improved forecasts while losing solves.
* [Adding features from forecasts](../hypotheses/traced-learning-from-activations.md#more-accurate-search-at-the-longer-limit-despite-worse-action-predictions) increased forecast loss 2.16% while tune solves moved −1.03 points at 25k and +1.37 at 100k.
* [Learning what examples share](../hypotheses/learning-from-what-examples-share.md#the-direction-shared-by-examples-predicts-successful-operations) cut action log loss by 0.52% and changing only direction cut it by 0.57%. Test both during search.
* [Testing the summary in search](../hypotheses/learning-from-what-examples-share.md#better-action-prediction-did-not-improve-live-search) changed 72.04% to 71.99% at 10k. Better action prediction can also mean preferring the wrong answer.
* [Transferring the summary](../hypotheses/learning-from-what-examples-share.md#the-prediction-gain-depends-on-which-learner-uses-it) helped only the logistic learner, by 0.12% and 0.33% in action loss. The difference between learners was larger.
* [Keeping earlier examples](../hypotheses/learning-by-refitting-search-prices.md#better-forecasts-and-fewer-solutions-on-both-streams) cut action log loss by 9.51% and 7.90% but lost 1.38 and 1.60 solve points on typed lists.
* [Swapping training histories](../hypotheses/learning-by-refitting-search-prices.md#what-the-forecast-got-right-and-the-search-got-wrong) attributed most of the loss to prices. Forecasts got worse among operations with identical types.
* [Splitting the stack predictions](../hypotheses/learning-by-refitting-search-prices.md#the-logistic-fit-still-works-well-on-stack-programs) attributed 68.56% of the logistic gain in forecasts to argument types. Keep the logistic learner.
* [Fitting for a search budget](../hypotheses/learning-for-a-search-budget.md#a-mixture-helps-at-the-shortest-limit) Mixing log loss with a cost forecast raised 10k solves from 72.04% to 72.63%. Check time and simpler weighting.
* [Charging for the budget loss](../hypotheses/learning-for-a-search-budget.md#the-short-search-gain-survives-whole-job-timing) At 10k the gain of 0.58 points survived the whole job at effectively tied cost. Check transfer to training tune.
* [Matching the weights](../hypotheses/learning-for-a-search-budget.md#static-weights-recover-nearly-all-the-gain) The mix at 72.63% tied shuffled offsets and matching weight by search direction. Fixed practice weights reached 72.58%.
* [Checking practice weights on tune](../hypotheses/learning-for-a-search-budget.md#the-short-search-gain-does-not-transfer-to-training-tune) Keep ordinary training. At the affordable limit it tied fixed weights at 71.48%. The mix fell to 70.45%.
* [Predicting whole program sketches](../hypotheses/learning-the-shape-of-a-solution.md#repeated-sketches-recover-familiar-answers-early) Learning shapes raised recovery of archived answers in the first 256 proposals from 40.33% to 41.70% with full practice. Only 0.48% of late successes were recovered.
* [Missing program structures](../hypotheses/learning-the-shape-of-a-solution.md#the-missing-structures-matter-more-than-input-names) Supplying the correct structure put 61.43% of late targets within 2048 proposals. Unbinding reads alone left only 22.86% of late structures represented.
* [Generating a tree from the goal](../hypotheses/learning-the-shape-of-a-solution.md#learning-to-generate-the-tree-helps-before-filling-the-holes) A separate model for the final choice raised late structure coverage from 21.43% to 26.67% with full practice. Whole programs remained out of reach.
* [Two prices in the combined solver](../hypotheses/traced-learning-when-to-finish.md#blending-roles-saves-executions-on-excluded-sources) Blended prices saved 5.81% of executions at 50k and lost 0.19 solve points. Keep a shared learner.
* [Penalties from repeatable updates](../hypotheses/traced-learning-a-basis.md#better-forecasts-from-agreement-and-more-short-solves-from-a-constant-penalty) Agreement cut log loss by 0.47%. A constant penalty of 32 improved 10k solves from 72.04% to 72.67% before timing.
* [Doubling the penalty at 10k](../hypotheses/traced-learning-a-basis.md#penalty-32-passes-the-short-comparison-on-excluded-sources) At 72.67% the stronger penalty saved 0.90% CPU and 0.74% elapsed. The gain reversed on training tune.
* [Local references in search](../hypotheses/traced-learning-when-to-reuse-a-value.md#reusing-a-value-reaches-familiar-answers) At 200k, 1.36% of requests returned a program with a discounted reference. None were new solves.
* [Transfer of a stronger penalty](../hypotheses/traced-learning-a-basis.md#the-short-gain-reverses-on-training-tune) The 10k gain reversed on training tune, 69.42% vs 71.13%. Keep penalty 16.
* [Replay from competing programs](../hypotheses/learning-to-replay-search-decisions.md#repricing-predicts-outcomes-but-misses-close-decisions-between-policies) At 200k, replay cut squared solve error 24.32% vs votes and ranked close policies correctly only 50.00% of the time.
* [Choose searches to repeat](../hypotheses/learning-which-searches-to-repeat.md#old-grades-and-execution-counts-suffice-for-active-evaluation) At 50k earlier grades and work cut variance in policy comparisons by 39.45% at matched expected executions. Test timing and transfer.
* [Sampling on typed chains](../hypotheses/learning-which-searches-to-repeat.md#the-selection-rule-transfers-to-typed-chains) The same rule cut paired variance 68.80% and 56.27% at matched expected calls on fixed histories.
* [Balancing the cost of comparisons](../hypotheses/learning-which-searches-to-repeat.md#ordering-by-past-work-stabilizes-actual-work) Sorting by past cost cut the spread of actual stack work by at least 74.00% at the 20% target.
* [Live cost of comparing policies](../hypotheses/learning-which-searches-to-repeat.md#comparing-new-solvers-costs-less-for-the-precision) Past grades and costs cut the variance of solve differences by 29.41% at 2.89% less CPU and 2.43% less elapsed after loading histories and new policies.
* [Keeping the linear part](../hypotheses/traced-learning-from-activations.md#keeping-the-linear-part-loses-the-tune-advantage) gained 0.86 points on tune and lost 0.27 on excluded sources. Keep the original observations.
* [Removing a label before forecasting it](../hypotheses/traced-learning-to-calibrate.md#removing-the-label-recovers-part-of-the-gap) cut loss by 3.01% vs the moment rule but left a 3.16% gap to the full fit.
* [Using action frequency](../hypotheses/traced-learning-to-calibrate.md#accounting-for-action-frequency-closes-little-of-the-gap) narrows that to 2.99%. Keep the full fit.
* [Balance predicted frequencies](../hypotheses/traced-conserving-action-counts.md#matching-practice-frequencies-makes-unseen-programs-less-likely) Moving 7.64% of the forecast mass to recover practice counts increased loss 0.36% and lost 0.29 points at 175k.
* [Update from forecast errors](../hypotheses/learning-from-errors-in-call-forecasts.md#better-prediction-of-submitted-calls-with-no-clear-gain-in-solves) after each named answer. At 175k the solver predicted its own calls 5.28% better but gained an uncertain 0.29 points.
* [Shorten the history](../hypotheses/learning-from-errors-in-call-forecasts.md#short-memory-helps-on-repeats-and-loses-the-effect-after-shuffling) for grouped requests. Repeats gained 1.72 points but the overall gain vanished on shuffling. Full memory predicted independent calls 1.55% worse.

</details>

<details>
<summary>Can early stops teach when to continue?</summary>

* [Counting the time actually spent](../hypotheses/traced-learning-from-stopped-searches.md#accounting-for-early-stops-helps-but-cuts-off-later-learning) beat treating each miss as a full search.
* [Calibration](../hypotheses/traced-learning-from-stopped-searches.md#recalibration-restores-exposure-but-does-not-beat-cost-alone) restored the evidence available for learning. Keep cost alone as the control. A stronger test needs a source of information about future success beyond the present request.

</details>

<details>
<summary>Where is there redundant work?</summary>

* [Predicting summaries](../hypotheses/traced-learning-to-skip-intermediates.md#new-pairings-help-but-one-rule-accounts-for-the-ordinary-saving) saved 1.95% of ordinary execution fuel, all from counting elements at even positions.
* [With wiring fixed](../hypotheses/traced-optimizing-whole-programs.md#the-extra-freedom-buys-little-and-changes-answers), even the signal to optimize was small.
* [Cost of running an answer](../hypotheses/traced-composing-practice-questions.md#a-correct-but-expensive-answer-explains-most-of-the-extra-cpu) explained 81.30% of the extra CPU in the first composition run on tune.

</details>

<details>
<summary>When can the solver translate past answers?</summary>

* [Translating answers](../hypotheses/traced-reusing-answers-under-symmetry.md#translation-saves-calls-but-misses-exceptions) saved 12.36% of calls on new symbols after excluding procedures with mismatches.
* [Fresh discovery](../hypotheses/traced-reusing-answers-under-symmetry.md#changing-the-palette-exposes-other-exceptions) missed exceptional symbols even with simple copy rules.
* [Checking common outputs](../hypotheses/traced-reusing-answers-under-symmetry.md#earlier-programs-anticipate-numeric-exceptions-and-miss-spaces) caught the stack exceptions but missed spaces in text.
* [Paying for all probes](../hypotheses/traced-reusing-answers-under-symmetry.md#learning-eats-most-of-the-saving) left 1.32% CPU savings on later stack and losses on Python. Keep direct calls for these workloads.

</details>

<details>
<summary>Can a solver invent an efficient algorithm?</summary>

* [Learning a replacement on every program](../hypotheses/traced-testing-replacements.md#learning-a-replacement-pays-on-repeated-prefixes) saved 31.66% CPU on repeated stack prefixes and 14.24% on numbers. Text disagreed on 0.49% of jobs.
* [Testing both orders and repetitions](../hypotheses/traced-testing-replacements.md#asking-about-both-orders-fixes-the-text-error) fixed the known error.
* [New programs](../hypotheses/traced-testing-replacements.md#new-programs-allow-fewer-replacements) allowed fewer replacements.
* [Repeated prefixes still saved 12.98% CPU](../hypotheses/traced-testing-replacements.md#the-saving-transfers-when-every-prefix-matters) on new stack programs.
* [Sharing inputs](../hypotheses/traced-testing-replacements.md#shared-inputs-narrow-the-gain) cut this to 9.92%.
* [Learning repeat counts](../hypotheses/traced-testing-replacements.md#learning-the-response-to-a-repeat-has-little-reach) added 0.80 points of new stack coverage.
* [Sharing outputs](../hypotheses/traced-sparse-sets-of-answers.md#two-features-save-more-calls-than-a-better-order) avoided 35.56% of calls. Choosing the order bought little beyond combining pairs.
* [The rank bound](../hypotheses/traced-sparse-sets-of-answers.md#every-library-reaches-the-rank-bound) certifies 39.55% of functions is optimal with those equations.
* [Weighting by cost](../hypotheses/traced-sparse-sets-of-answers.md#most-of-the-skipped-calls-were-cheap) reached the fresh fuel bound of 10.50% saved before overhead.
* [An argument recurring](../hypotheses/traced-staging-calculations.md#a-repeated-argument-is-rarely-enough) identified only 3.54% repeated fuel at 100k.
* [Identical remaining computations](../hypotheses/traced-staging-calculations.md#full-states-meet-too-late-to-save-much-work) cover 2.39%. Revisit reuse when one problem needs many successive answers.
* [Using another answer as a key](../hypotheses/traced-learning-cache-keys.md#earlier-answers-let-different-inputs-share-more-work) reached 18.15% of direct fuel in correct hits on full tables.
* [Predicting remaining work](../hypotheses/traced-learning-cache-keys.md#a-learned-difference-predicts-the-remaining-work) helped at the fuel boundary.
* [In actual search](../hypotheses/traced-learning-cache-keys.md#few-learned-keys-arrive-in-time-to-help-search) correct reuse with simple checks reached just 2.50%. Keep the ordinary transition table.
* [Selecting expensive operations by fuel](../hypotheses/traced-specializing-execution.md#the-expensive-operations-change-after-practice) located 35.58% of practice CPU but 12.91% after learning.
* [Look inside the operations](../hypotheses/traced-specializing-execution.md#loop-bodies-predict-more-of-the-next-job-than-operation-names) Expensive loop bodies in practice covered 28.87% of deployment CPU versus 15.28% by outer name.
* [Compile shared loop bodies](../hypotheses/traced-specializing-execution.md#translating-every-supported-loop-saves-time-without-profiling) Translating all supported literal bodies saved 8.01% CPU and 6.52% elapsed at 100k on training tune with a warm build.
* [Reinvest after compiling loops](../hypotheses/traced-specializing-execution.md#faster-loops-save-a-tenth-of-the-full-job-at-the-original-limit) At 225k identical programs cost 12.41% less CPU and 10.45% less elapsed with cached builds. At 300k solves rose from 77.35% to 77.40%.
* [Reuse the loop compiler on dev](../hypotheses/traced-specializing-execution.md#on-reused-dev-the-faster-learner-keeps-the-same-successes) Identical 67.83% solved with 13.86% less CPU and 11.73% less elapsed at 175k. At 250k solves reached 68.00%, a gain consistent with zero.
* [Compiling callers too](../hypotheses/traced-specializing-execution.md#compiling-callers-narrowly-misses-on-elapsed-time) saved 5.60% CPU and 4.73% elapsed on training tune. Keep the public compiler.
* [Cache integer identities](../hypotheses/traced-specializing-execution.md#caching-integer-identities-does-not-improve-the-compiler) only for replication. The recent-value table increased elapsed time by 1.00% over compiling callers.
* [Translate exact programs during search](../hypotheses/traced-specializing-execution.md#translating-exact-programs-at-runtime-saves-little) Accumulating fuel saved only 1.01% CPU at 100k on training tune. Check whether passing captured values separately improves reuse.
* [Pass captured data to shared code](../hypotheses/traced-specializing-execution.md#sharing-code-across-captured-values-repays-translation) A small cache saved 10.69% deployment CPU and 8.42% elapsed on training tune at 100k and 10.44% and 8.63% at 400k.
* [Enable translation in the public solver](../hypotheses/traced-specializing-execution.md#the-public-loop-compiler-saves-time-even-after-a-build) At 175k `--compile-loops` preserved all answers at 67.83% solved on reused dev and saved 16.17% CPU and 13.46% elapsed. Charging one build preserved 15.06% and 8.13% savings.
* [Allowing changes across operations](../hypotheses/traced-optimizing-whole-programs.md#the-extra-freedom-buys-little-and-changes-answers) saved 2.00% unseen fuel but retained only 78.63% accuracy on changed programs. Keep the originals.

</details>

<details>
<summary>What can a black-box program teach about its output?</summary>

* [Group tests for input positions](../hypotheses/traced-learning-positions.md#position-tests-recover-more-sequence-programs) raised exact sequence recovery from 50.00% to 57.69% for stack and 51.77% to 68.09% for text. Length alone explains most of the gain on Python numbers.
* [One loop trained on lengths up to 8](../hypotheses/traced-learning-positions.md#short-examples-can-teach-longer-layouts) added 4.49 points on stack and 4.26 on text through 64.
* [Paying for the loop](../hypotheses/traced-learning-positions.md#learning-the-loop-pays-on-repeated-stack-prefixes) saved 21.67% CPU on repeated stack prefixes and cost more for final answers and text.
* [Singletons](../hypotheses/traced-learning-positions.md#singletons-preserve-the-behavior-on-both-collections) saved 11.85% CPU on new programs with full agreement.
* [Learned loops](../hypotheses/traced-learning-positions.md#the-short-learner-can-outlast-its-teacher) kept computing correct outputs when the teacher ran out of fuel.
* [Factoring the program](../hypotheses/traced-learning-positions.md#separating-movement-and-computation-recovers-more-code) improved recovery but increased interpreter work.
* [Checking execution cost](../hypotheses/traced-learning-positions.md#a-cost-check-removes-the-expensive-replacements) saved 11.27% and 12.96% of fuel on eligible programs.
* [Including discovery](../hypotheses/traced-learning-positions.md#faster-emitted-programs-do-not-pay-for-discovery) favored the originals in every rotation.
* [Recognizing a state from changes](../hypotheses/traced-learning-changes-of-state.md#changing-the-state-recovers-more-programs) raised recovery from 16.00% with one state to 23.20% on new stack procedures.
* [Triples with repeated items](../hypotheses/traced-learning-changes-of-state.md#a-short-test-exposes-a-wrong-text-machine) exposed a missed text error. Varying the length of the checks saved 86.38% of symbols with full agreement through 32 on stack.
* [Including discovery](../hypotheses/traced-learning-changes-of-state.md#learning-the-state-costs-most-of-what-it-saves) leaves 2.65% CPU saved on stack versus 9.41% for simpler rules.
* [Proving a state budget insufficient](../hypotheses/traced-learning-changes-of-state.md#the-smaller-problem-can-certify-that-learning-will-fail) saved 54.49% of input symbols on stack and 67.75% on numbers.
* [Discovery CPU fell](../hypotheses/traced-learning-changes-of-state.md#a-small-alphabet-halves-discovery-time) 49.27% and 56.15%, still short of beating the simple catalogue after paying for both.
* [A suffix after a repeat](../hypotheses/traced-learning-changes-of-state.md#a-test-after-repetition-reveals-the-missing-state) repaired the text error but missed a synthetic switch.
* [Skipping answers in a stream](../hypotheses/traced-learning-changes-of-state.md#skipping-answers-changes-when-learning-pays) left only dense stack workloads above the saving threshold for learning. With shared starts the cache alone saved 22.71% CPU on stack and 30.15% on numbers.
* [Switching between workloads](../hypotheses/traced-learning-changes-of-state.md#the-changing-workload-needs-closer-timing-pairs) showed apparent savings of 11.85% CPU and 11.73% elapsed between two methods making the same Python calls. Recheck batch by batch.
* [Learning on changing workloads](../hypotheses/traced-learning-changes-of-state.md#learning-pays-on-top-of-a-selective-cache) saved 5.05% CPU and 4.95% elapsed on stack, 5.49% and 5.51% on Python over the same cache rule alone. Always combining both was faster on stack.
* [Learning from requested answers](../hypotheses/traced-learning-changes-of-state.md#requested-answers-teach-the-rules-but-miss-rare-failures) recovered 100% of the actively learned updates on stack and numbers, but only 98.92% of the proposed stack replacements were exact throughout.
* [Checking every symbol](../hypotheses/traced-learning-changes-of-state.md#covering-every-position-can-miss-a-rare-interaction) in both positions left a wrong update that disagreed on just 0.49% of ordered pairs.
* [Changing the alphabet](../hypotheses/traced-learning-changes-of-state.md#all-pairs-pass-on-a-range-where-longer-requests-fail) to multiples of four left 100% of active stack replacements exact on pairs but just 95.41% on longer blocks. Prior timing applies to the original workload.
* [Mixing short and long checks](../hypotheses/traced-learning-changes-of-state.md#a-short-test-and-a-long-reversal-caught-the-false-updates) with partners chosen by contrasting outputs caught all failures on the original panel. [Fresh joint histories](../hypotheses/traced-merging-updates.md#matching-local-operations-is-insufficient-on-mixed-inputs) exposed incorrect updates. Setup took 20.98% of separate practice calls and 140.81% of its input symbols on original stack programs.
* [Timing the new learner](../hypotheses/traced-learning-changes-of-state.md#the-first-direct-answers-pay-for-learning-at-different-rates) on dense requests saved 9.63% CPU and 9.70% elapsed on stack and 10.93% and 11.05% on numbers. Separate practice was still faster on stack.
* [Public prefix updates](../hypotheses/traced-learning-changes-of-state.md#replaying-the-reusable-prefix-learner) reproduced 100% of the queries, installation decisions and audited answers on both machines. See the [guide example](GUIDE.md#learn-from-prefix-answers-already-requested) and the limits of finite checks.
* [Balancing each timing position](../hypotheses/traced-learning-changes-of-state.md#learning-on-requests-paid-by-375-of-demand) put the first clear savings at 37.5% of dense demand on both machines. Final CPU and elapsed savings were 9.66% and 9.64% on stack and 11.50% on both clocks on Python numbers.
* [Timing the original public learner](../hypotheses/traced-learning-changes-of-state.md#the-original-public-learner-saved-time-on-both-machines) on dense requests saved 9.95% CPU and 9.97% elapsed on stack and 7.78% and 7.82% on Python numbers. Both beat direct execution in every order at the end.
* [Computing only requested values](../hypotheses/traced-learning-changes-of-state.md#the-caller-and-the-learner-need-different-answers) saved 24.66% CPU and 24.78% elapsed on checking stack updates, 38.36% and 38.28% on applying them. These exclude the original teacher.
* [Batch prefix evaluation](../hypotheses/traced-learning-changes-of-state.md#batch-serving-preserved-the-decisions-and-the-refusals) matched 100% of the earlier decisions, probes and audited predictions on both machines. The [same API](GUIDE.md#learn-from-prefix-answers-already-requested) works with lists and iterators.
* [Timing the batch learner](../hypotheses/traced-learning-changes-of-state.md#learning-still-pays-after-batching-but-the-incremental-gain-varies) gave savings over the faster direct control of 9.48% CPU and 9.49% elapsed on stack and 5.30% and 5.28% on Python numbers. The smaller difference from the earlier learner changed sign across orders.
* [Learning under changing demand](../hypotheses/traced-learning-changes-of-state.md#learning-still-saves-time-when-demand-changes) saved 3.73% CPU and 3.81% elapsed over the faster selective cache on stack, 6.94% on both clocks on Python. The best cache policy differed.
* [Ranking long checks](../hypotheses/traced-learning-changes-of-state.md#previous-failures-rank-long-checks-but-cannot-safely-remove-them) caught 85.71% of fresh stack failures at 30.37% of the input symbols. Accuracy among accepted rules fell to 99.31%. Keep the full checks.
* [Merging rules across input ranges](../hypotheses/traced-merging-updates.md#matching-local-operations-is-insufficient-on-mixed-inputs) passed 100% of the mixed audit after short and long cross-checks. A fresh joint fit on irregular stack inputs passed 97.87%. Independent local rules also made mistakes.
* [Allowing equivalent update rules](../hypotheses/traced-merging-updates.md#equivalent-local-rules-recover-every-correct-joint-rule-on-this-panel) recovered 100% of the correct joint fits on both machines with 100% accuracy after validation. Used up to 6.93% of fresh calls, but up to 108.74% of the extra symbols when the caller needed the histories anyway.
* [Public checked merge](../hypotheses/traced-merging-updates.md#a-reusable-merge-reproduces-the-frozen-decisions) reproduced 100% of the decisions, probes and costs. See the [runnable example](GUIDE.md#merge-rules-from-disjoint-input-sets).
* [Extending a single program](../hypotheses/traced-merging-updates.md#unfamiliar-symbols-can-break-a-locally-correct-update) preserved every correct joint fit at lower cost. Checking new symbols only against old ones admitted incorrect rules, down to 98.11% accuracy on scaled stack inputs.
* [Checking new symbols together](../hypotheses/traced-merging-updates.md#an-update-can-preserve-an-error-no-new-pair-reveals) preserved all correct joint fits but missed old and mixed errors. On fresh multiples of five even refitting passed only 96.00% of audits among accepted rules.
* [Planning shared answers](../hypotheses/traced-planning-shared-answers.md#a-few-simple-relationships-supply-many-of-the-python-answers) replaced 28.33% of later Python numerical procedures, 25.00% of text and 7.20% of stack. The earlier stack plan sometimes answered when it should refuse. Time against sharing code prefixes.
* [Paying for shared answers](../hypotheses/traced-planning-shared-answers.md#buying-demonstrations-separately-erases-the-savings-on-every-machine) separately raised CPU 3.19% on stack, 9.14% on numbers and 86.11% on text despite 100% agreement. Share literal code prefixes when available.
* [Learning from paid answers](../hypotheses/traced-planning-shared-answers.md#learning-on-the-first-batch-saves-cpu-on-numbers-and-fails-a-text-replay) saved 21.45% CPU and 21.64% elapsed on long numerical workloads. A fresh text replay exposed a false shortcut despite 100% agreement on the timed stream. Use exact prefix sharing with source access.
* [Short challenges](../hypotheses/traced-planning-shared-answers.md#short-challenges-solve-the-known-problem-and-fail-on-other-programs) protected 100% of later text plans, but 0% of numerical plans under input shift. Random checks protected 81.25% on those numbers.
* [Learning checks from old failures](../hypotheses/traced-planning-shared-answers.md#earlier-failures-teach-a-numerical-check-that-misses-text-mistakes) raised the share of exact plans under shift from 12.50% to 62.50%. It helps numbers but misses a failure caught by varying lengths on text.
* [Reserving checks for new errors](../hypotheses/traced-planning-shared-answers.md#one-learned-check-and-a-reserve-for-novel-failures-work-together-on-python) protected 100% of plans on the later Python inventories. Transferred to stack it protected 12.50% with a narrow start. Keep ordinary stack execution.
* [Paying to challenge shortcuts](../hypotheses/traced-planning-shared-answers.md#systematic-checks-preserve-the-savings-on-longer-jobs) left 16.18% CPU savings on numbers and 11.76% on text at the long horizon, with every reply correct. With source available share prefixes directly.
* [The shared learner](../hypotheses/traced-planning-shared-answers.md#the-public-learner-saves-time-when-the-caller-can-see-only-answers) saved 16.65% CPU on numbers and 12.19% on text with 100% agreement. The additional gain on top of code sharing failed to replicate.
* [Combining anonymous answers](../hypotheses/learning-a-basis-of-answers.md#position-reveals-a-hidden-branch-but-arithmetic-transfers-better) recovered swap case from upper and lower case on earlier text. Matching by position added 0.00 points on the later collections. Arithmetic transferred but missed saturation.
* [Run the state learner](GUIDE.md#learn-a-state-from-changes-in-an-answer) to reproduce the fits.
* [Learning programs for unseen items](../hypotheses/traced-programming-state-transitions.md#learning-the-state-is-easier-than-writing-the-update) recovered 6.99% of new integer stack procedures. Supplying correct updates reached 23.53%.
* [Learning a cycle in the changes](../hypotheses/traced-programming-state-transitions.md#learning-a-cycle-in-how-the-updates-change) recovered 20.59% on new stack and 15.91% on new Python without those extra answers.
* [Testing up to magnitude 1024](../hypotheses/traced-programming-state-transitions.md#longer-confirmation-loses-correct-programs) preserved both results. A stricter check lost 2.94 points on stack.
* [Extend a state machine](GUIDE.md#extend-the-machine-to-new-integers) to try it. Consider compiling only when the remaining workload can repay discovery.

</details>

## Decisions from traced search and learning

[Budgets](#choosing-a-reference-job) · [Policy and practice](#what-to-change-next) · [Reproduction](#reproducing-the-controls) · [Learning beyond the current solver](#other-open-questions) · [Earlier results](#evidence-from-earlier-comparisons)

### Choosing a reference job

**Start from the cost of a complete job.** For the
[smaller dev job](../hypotheses/traced-selective-verification.md#a-shorter-dev-job-improves-from-6350-to-6583)
use 100k practice with selective verification and
100k deployment. With warm builds this raises 63.50%
to 65.83% at lower cost than ordinary verification
and 50k deployment. Wrong goes from 17.83% to 19.33%.
The advantage over the other learners is uncertain. For a longer
deployment, [extending cheap searches](../hypotheses/traced-compute-allocation.md#cheap-executions-identify-better-extensions-than-the-next-price)
in replay gave 76.33% vs 75.91% at matched
search cost. [Using a threshold from
practice](../hypotheses/traced-compute-allocation.md#a-threshold-from-a-cheaper-policy-survives-the-change-in-workload)
gave 76.38% vs 76.01% in replay. [Live allocation](../hypotheses/traced-compute-allocation.md#the-live-scheduler-fits-the-150k-budget-by-a-narrow-margin)
reached 76.38% vs 76.04% at 150k with only
0.10% less elapsed. The solve difference is
uncertain. A fixed rule solved slightly more
but ran over budget. The [frozen dev comparison](../hypotheses/traced-compute-allocation.md#the-practice-cutoff-does-not-improve-traced-dev)
found 66.00% with a threshold from practice versus 66.17%
at 150k. A fixed rule matched that solve rate, saved
3.28% CPU and 3.12% elapsed, and increased incorrect
submissions from 20.33% to 20.50%. Keep the uniform
limits above.

**Use [`--optimizer pcg`](../hypotheses/traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
for a new one-pass fit.** This preserved every
submission and cut total CPU by 3.51% and elapsed
by 18.02% at 100k. At 400k it saved 1.90% and
11.72%. At 110k it kept 65.83% with more errors.
Keep the old limits. See the [command](GUIDE.md#fit-action-prices-with-preconditioned-conjugate-gradients).

For a larger single traced dev deployment the [verified pass](../hypotheses/traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
reaches 67.50% at the short reference budget.
[At the same scheduler settings](../hypotheses/traced-refining-examples.md#one-pass-still-wins-the-short-job-with-the-same-scheduler)
it beats corrected practice at 65.00% with
7.69% less CPU and 25.36% less elapsed. Wrong
answers rise from 17.17% to 22.33%. A second
similar deployment would use up the CPU saving.
[Using both scheduling options](../hypotheses/traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost)
saves 18.17% CPU and 15.41% elapsed with the
same decisions. Then add [selective verification](../hypotheses/traced-selective-verification.md#same-dev-answers-with-less-verification-work)
only to offline practice. With builds cached,
this saves another 10.08% CPU and 8.46% elapsed
for the complete job with the same learned model.
[Using the cheaper fit throughout](../hypotheses/traced-revising-practice.md#what-faster-training-buys-on-traced-dev)
raises 65.00% to 67.33% in three stages with 200k
deployment. For one batch a single verified pass at
500k solves 67.67% with 7.30% less CPU and 16.71%
less elapsed, but 22.67% wrong versus 20.67%.
For long searches compare the cheaper three stages
at 1M with indexed search. They preserve 69.50% at
10.01% less CPU and 19.67% less elapsed. For learning from visible requests alone use
[25k practice and 100k deployment](../hypotheses/traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev)
at 64.50% with the cheaper index, or [extend to 125k](../hypotheses/traced-refining-examples.md#cheaper-backward-requests-also-transfer-to-dev)
for 64.94% if the extra errors are acceptable
(19.06% to 20.11%). [Cutting that practice further](../hypotheses/traced-practice-horizon.md#the-savings-were-real-but-the-shorter-practice-lost)
lost even with extra deployment search on excluded
training groups. The budgets differ. See the [run guide and evidence index](GUIDE.md#resume-the-traced-learning-experiments).

### What to change next

At the smaller 50k job budget [reinvesting verification
savings](../hypotheses/traced-selective-verification.md#verification-savings-buy-solves-on-excluded-sources)
raised solves from 74.72% to 76.04% on excluded sources.
[Learning from every submission](../hypotheses/traced-selective-verification.md#trajectories-alone-nearly-tie-the-filtered-learner)
nearly tied when given extra search. A cheaper label is
useful for the verified solver. Keep a control with no
grading to test whether the extra information matters.

**Keep 100k practice for the verified learner.**
[Shortening it to 25k](../hypotheses/traced-when-to-stop-practice.md#more-search-did-not-restore-the-value-of-longer-practice)
preserved 98.09% of the compression benefit. At the
same deployment limit, 4+ solves fell from 62.22% to
59.69% on excluded sources. Reinvesting the savings
brought that to 60.81% and increased wrong answers.
[Crossing the library and the fit examples](../hypotheses/traced-when-to-stop-practice.md#deeper-practice-also-teaches-when-to-use-a-function)
attributes 1.76 of the 2.53 points at 4+ to better
lessons for prices. Requests solved only with more
search provided most of the gain in the original
library. [Predicting returns before searching](../hypotheses/traced-predicting-practice-value.md#predicting-returns-from-the-request-missed-the-target)
missed the recovery target. [Checking a proposed
early exit](../hypotheses/traced-when-to-stop-practice.md#verification-rescued-every-displaced-practice-solution)
retained every practice solution on 83.42% of the
attempts. [Checking sooner](../hypotheses/traced-when-to-stop-practice.md#earlier-checks-preserve-practice-solves-but-change-the-lessons)
cut practice CPU a further 2.94% but lost 0.84
points on later 4+ requests. Keep the single check. [Reinvesting the saving](../hypotheses/traced-when-to-stop-practice.md#more-search-after-verifying-early-answers)
reached 76.42% against 76.04% on excluded sources
with 3.25% less CPU and 3.71% less elapsed. The
difference in solves is uncertain. [Supplying a
counterexample on rejection](../hypotheses/traced-feedback-and-discovery.md#counterexamples-improve-retries-without-improving-transfer)
improved the repairs from 15.75% to 29.13%. On
later problems plain retries, random feedback and
counterexamples all led to 76.33%. [Predicting
mistakes during deployment](../hypotheses/traced-pricing-answers.md#predicting-mistakes-keeps-the-solve-rate-in-replay)
preserved 76.42% with 22.72% fewer attempts in
replay. [With a cutoff learned in practice](../hypotheses/traced-pricing-answers.md#sharing-the-fit-buys-more-search-by-a-narrow-margin),
deployment alone saved 13.82% CPU and 13.07% elapsed
at 200k. With training included, 250k reached 76.62%
against 76.42% for waiting. The 0.195-point gain fell
short of the 0.20 target and 250k exceeded the faster
reference's elapsed time by 0.86%. For repeated use,
compare to preferring short answers and accepting
all with extra search. [In a repeated deployment](../hypotheses/traced-pricing-answers.md#reuse-saves-time-and-matches-solves-after-reinvestment)
with less practice, 250k matched 74.60% with 5.66%
less CPU and 4.40% less elapsed. Wrong rose from
19.05% to 19.26%. No clear gain over the alternatives
at covering cost. [On dev with full practice](../hypotheses/traced-pricing-answers.md#the-predictor-saves-deployment-time-on-dev-and-preserves-the-same-successes)
the same 67.00% were solved at 200k with 12.08%
less deployment CPU and 11.78% less elapsed.
Whole-job savings were 6.52% and 4.67%. For a
single deployment keep the public recipe. At its
smaller budget the experimental predictor's 66.33%
was only 0.50 points [−0.73, 1.78] ahead.
With PCG and delayed execution in practice,
[Predicting early exits on dev](../hypotheses/traced-pricing-answers.md#prediction-saves-time-at-200k-on-dev-and-misses-the-smaller-budget)
saved 6.73% CPU and 5.38% elapsed over waiting
at 200k for the same 67.00%. At the smaller
budget it solved 66.50%, a gain of 0.67 points
[−0.52, +1.91] over the ordinary learner.

[Length and pairing information](../hypotheses/traced-pricing-answers.md#two-numbers-predict-mistakes-and-miss-some-good-exits)
predict errors at 82.10% AUC against 84.82% for
the full rule. [Transferring the weights to Python](../hypotheses/traced-pricing-answers.md#an-error-in-python-need-not-be-repairable)
gave 63.99% AUC and no clear advantage when
selecting answers to check. Evaluate what the
learner can repair as well as what it can detect.

[Reusing entire programs during practice](../hypotheses/traced-episodic-memory.md#complete-answers-recur-mainly-on-cheap-requests)
could serve 10.25% of requests but save only 1.70% of
search CPU even with free selection. [Sharing forward
search](../hypotheses/traced-reusing-answers.md#the-new-fit-puts-sharing-near-the-cutoff)
projects a 9.98% saving on practice CPU with an input-only
ordering. With the actual order it is only 6.40%, before
paying for sharing. Keep independent searches. [A temporary
price update](../hypotheses/traced-feedback-and-discovery.md#the-temporary-guide-solves-more-and-teaches-less)
raised practice solves to 71.51% on fewer attempts,
spent 19.39% more practice CPU and lost 0.78 points
on later requests. [Changing the solved set and
changing answers on shared successes](../hypotheses/traced-feedback-and-discovery.md#the-temporary-guide-favors-paths-that-it-already-likes)
each explained about half the 4+ loss under the
initial dictionary. Keep the original practice guide.
[Pricing each operation by its observed work](../hypotheses/traced-pricing-execution.md#paying-attention-to-execution-saves-time-and-loses-longer-solutions)
cut deployment CPU by 15.40% but lost 1.12 points
at 4+. Ordering those costs by code length did
at least as well on time. [Predicting execution
cost from the request](../hypotheses/traced-pricing-execution.md#a-better-estimate-of-cost-still-loses-longer-solutions)
reduced forecast error by 31.98%. Penalizing only
unusually expensive actions saved 3.67% CPU and
lost 0.42 points at 4+. Keep the original model.

[Learning cheaper implementations by example](../hypotheses/traced-learning-rewrites.md#a-fresh-panel-misses-errors-that-new-callers-expose)
found arithmetic shortcuts. All substitutions passed
fresh synthetic examples. Only 95.51% of rewritten
solutions were still correct in new contexts. [Starting tests with short programs](../hypotheses/traced-learning-rewrites.md#cheap-inputs-expose-the-failures-that-random-probes-missed)
caught 85.71% of the regressions. Shuffling the
second argument did just as well. Keep ordinary
calls and include simple inputs in future checks.
[Varying constants together](../hypotheses/traced-learning-rewrites.md#varying-the-numbers-recovers-a-family-of-shortcuts)
recovered a family of arithmetic shortcuts. Tying
or shifting constants explained all the transfers.
[Combining the parameters of successive calls](../hypotheses/traced-learning-rewrites.md#learning-how-successive-filters-combine)
added 4.80 points on lists over simple controls.
The rules had 88.64% precision under resource
limits. Keep proposed shortcuts out of deployment.

**Use the new optimizer for cheaper training.**
[Using counts to set the size of an update](../hypotheses/traced-fitting-search-prices.md#counting-each-action-makes-a-difference-to-the-optimizer)
matched 99.971% of converged prices at 40 steps
and 100.00% at 80. [At 40 steps](../hypotheses/traced-fitting-search-prices.md#the-quicker-fit-preserved-every-submitted-program)
cold fitting saved 70.95% CPU and 70.84% elapsed
with identical submissions on excluded sources.
[The public command](../hypotheses/traced-fitting-search-prices.md#the-public-fit-preserves-submissions-and-cuts-elapsed-time)
saved 3.27% CPU and 20.61% elapsed across the
complete 100k job. Extending to 110k fit but
kept 75.74% solves. The dev savings above are
from a fresh measurement of the complete jobs.

[Updating without old questions](../hypotheses/traced-adapting-from-predictions.md#the-incoming-batch-can-stand-in-for-earlier-questions)
cut divergence from full retraining by 79.53%
over averaging the weights. The learner asks its
previous policy to predict actions on the incoming
requests and keeps the new weights near the old.
[Small updates match replay at 72.82%](../hypotheses/traced-adapting-from-predictions.md#a-small-update-saves-storage-but-has-no-clear-solve-advantage)
on excluded sources, with 70.57% smaller saved
state than double-precision replay. Encoding and
saving reduce the CPU advantage to 36.63% for
the update and 0.52% with deployment. Skipping
practice and buying search gives 72.80%. Full updates
trailed the simpler ridge learner by 0.54 points.
[Repeated updates](../hypotheses/traced-adapting-from-predictions.md#an-approximate-teacher-passes-its-mistakes-forward)
pushed the probability gap from replay to 16.29%
on shuffled sources and 22.76% when similar
requests arrived together. [Keeping a small memory
of questions](../hypotheses/traced-adapting-from-predictions.md#a-few-old-questions-reduce-drift)
reduced those gaps to 12.80% and 15.69%. The
extra memory was 24.88% of model size. [After
many updates](../hypotheses/traced-adapting-from-predictions.md#a-small-memory-improves-on-replaying-the-same-requests)
it beat replay of the same old questions by 1.64
points on grouped arrivals. But 73.81% vs 73.62%
using only incoming questions is inconclusive.
Ridge reached 74.38%. Keep ridge as a control.
[Signed edits](../hypotheses/traced-adapting-from-predictions.md#signed-changes-reproduce-refitting-when-all-requests-remain)
reconstruct the update when programs are shortened
by new functions. First try saving all features
at half precision. At 96 functions this disagreed
on 0.026% of prices. [Learning a smaller feature
basis](../hypotheses/traced-learning-a-basis.md#agreement-across-sources-predicts-actions-in-a-new-vocabulary)
from agreement across independent sources saved
73.25% of weights at the cost of 1.44% extra
log loss. [Accounting for correlated features](../hypotheses/traced-learning-a-basis.md#accounting-for-correlated-features-narrows-the-loss-gap)
reduced this gap to 0.44%. [In search](../hypotheses/traced-learning-a-basis.md#a-small-fitted-basis-nearly-ties-the-full-search-policy)
the version without source IDs reached 75.79%
vs 75.74% for the full fit. [Half precision](../hypotheses/traced-learning-a-basis.md#rounding-the-full-model-also-saves-half-the-file)
already saved 53.31% of file bytes and preserved
99.98% of prices. [Matching precision](../hypotheses/traced-learning-a-basis.md#less-fitting-work-at-equal-precision-survives-the-timing-repeats)
saved 27.97% of file bytes, 15.29% fit CPU and
0.73% of complete CPU. The extra 5% search did
not fit against dense half. [On dev](../hypotheses/traced-learning-a-basis.md#a-smaller-policy-on-traced-dev-takes-less-time-to-fit-and-more-cpu-overall)
the compact model reached 65.67% and 68.00%.
At 400k it beat input PCA by 1.33 points but
the difference against full is inconclusive.
It used more CPU than dense half at both caps.
Keep the full model.
[Early compression](../hypotheses/traced-learning-a-basis.md#choosing-the-basis-early-loses-predictive-information)
during online learning cost 6.82% in action loss.
Round the full statistics first when memory is
tight. [The stack
features transferred](../hypotheses/traced-learning-a-basis.md#a-stack-basis-predicts-typed-actions-better-than-input-pca)
to typed lists with 0.50% and 0.67% lower action
loss than PCA. The reverse failed. Learning
directions locally worked better on each machine.
[Live transfer](../hypotheses/traced-learning-a-basis.md#better-forecasts-did-not-transfer-to-live-search)
lost 1.10 and 0.98 points to ridge. Keep ridge
on typed lists. A [soft preference for those
directions](../hypotheses/traced-learning-a-basis.md#a-soft-preference-helps-new-actions-alone)
reduced loss on new calls by 1.40% but left
overall loss unchanged. On stack a [perfect
choice between the models](../hypotheses/traced-selecting-a-policy.md#confidence-does-not-resolve-the-disagreements)
could gain 1.07 points. Of that, 86.36% requires
replacing an apparent solution. Neither entropy
nor stability chose reliably. [Judging steps
from final outcomes](../hypotheses/traced-credit-from-outcomes.md#choosing-by-step-probabilities-loses-solutions)
reduced solves from 75.69% to 73.21%. Among
[actual repairs](../hypotheses/traced-credit-from-outcomes.md#the-estimated-step-risks-miss-the-sites-of-later-repairs)
the inferred risk rarely identified the changed
step. [Comparing siblings](../hypotheses/traced-credit-from-outcomes.md#earlier-steps-only-look-informative-against-their-ancestors)
removed the apparent value of earlier steps.
[Ambiguous steps](../hypotheses/traced-resolving-ambiguity.md#ambiguity-is-easy-to-generate-and-less-common-in-real-repairs)
arose on 91.70% of verified requests when
examples distinguishing the operations were
hidden. Actual one-step replacements can
gain just 0.68 points. [Context predicts the
original choice](../hypotheses/traced-resolving-ambiguity.md#context-helps-identify-the-original-step-but-switching-loses-ground)
at 58.27% after balancing the two directions
versus 53.38% from local features. Full
prediction matches it. Switching answers in
replay leaves 75.65% against 75.69%. Keep
the original choice.

**Keep the learned prices as the control.** On
[training tune](../hypotheses/traced-pricing-by-intervention.md#the-original-prices-already-separate-useful-functions-on-tune),
learning which individual functions to delay
improved on a random choice but lost to the
existing policy. Reversing the delays changed
4.60% of practice solve outcomes. The effect on
work was easier to predict than the effect on
solves. Look for supervision that distinguishes
conflicting answers on new problems. Do not pay
for extra randomized practice for this rule.
[Learning separate prices to finish and to reuse](../hypotheses/traced-learning-when-to-finish.md#a-cheaper-route-to-shared-successes-saves-little-overall)
cut attempts by 19.64% on shared successes at
100k on tune. They represented just 23.35% of
original search CPU. Overall CPU barely changed
and 74.91% became 74.57%. Keep one price.

[Pairing inputs and outputs](../hypotheses/traced-pairing-evidence.md#predicting-the-actions-better-did-not-improve-search)
helped predict practice actions slightly and didn't improve
search. [Remembering which continuations still work](../hypotheses/traced-hidden-loop-results.md#ordinary-search-wins-on-excluded-sources)
removed 89.36% of fallback calls. Ordinary search still won
72.67% to 71.41% on excluded sources. Skip that fallback.

### Reproducing the controls

The [public commands](../hypotheses/traced-practice-horizon.md#guide-commands-reproduce-the-short-dev-results)
reproduced the archived programs and grades.

[Refine pending arguments on demand](../hypotheses/traced-refining-examples.md#deferred-work-pays-for-a-longer-search)
when reproducing a new measurement. It preserved
every program on excluded training sources at the
original limit. At 125k it raised 75.13% to 75.45%
with both clocks covered. The [public repeat](../hypotheses/traced-refining-examples.md#the-public-command-also-pays-for-125k)
saved 14.42% CPU and 12.28% elapsed at equal
attempts, 8.83% and 7.47% at 125k. On dev the
corresponding savings were 15.51% and 13.92% at
100k, 6.15% and 6.03% at 125k. In the [dev replay audit](../hypotheses/traced-practice-horizon.md#the-longer-search-gains-beyond-direct-reuse-on-dev)
1.44 points [0.22, 2.73] of the 1.89 over learning
prices alone remain outside direct reuse. On excluded training
sources the [verified pass](../hypotheses/traced-refining-examples.md#the-verified-pass-gets-cheaper-too)
also saves 12.33% CPU and 11.28% elapsed at 400k.
Extending to 500k there did not buy more solves.
[Combining both scheduling changes](../hypotheses/traced-refining-examples.md#both-scheduling-changes-pay-for-the-verified-learner)
preserves 77.30% at 400k with 17.34% CPU and
15.98% elapsed saved. At 600k, the difference
is uncertain and 4+ is flat.

A [further delay based on learned prices](../hypotheses/traced-refining-examples.md#longer-search-still-fits-with-the-original-stopping-rule)
saves 10.81% CPU and 8.34% elapsed at 125k on
excluded training groups. It pays for 150k there,
raising 75.45% to 75.68%. At 175k the timing
margin changes sign across repeats. [On dev](../hypotheses/traced-refining-examples.md#type-delays-transfer-to-dev-but-more-search-barely-changes-solves)
use `--refine-joins --delay-by-type` with the
125k limit. This preserves 64.94% and saves
another 8.73% CPU and 6.87% elapsed. 150k reaches
65.06% but the gain is uncertain and errors rise
by 0.44 points. [Request-specific prices](../hypotheses/traced-refining-examples.md#request-specific-prices-make-more-work-avoidable)
gave the scheduler room to skip 19.04% of executions
on training tune, against 0.00% with learned
frequencies alone.

### Other open questions

1. **How long should a problem wait?**
   [Keep the evaluations of functions on old inputs](../hypotheses/traced-unfinished-requests.md#public-retry-reproduces-the-decisions-and-pays-its-way)
   when learning from a queue. Retrying with the
   final policy improves the batch from 69.85%
   to 71.32% while saving CPU and elapsed. It
   holds more memory and delays answers. [Review
   pays more when errors have a cost](../hypotheses/traced-agreement-across-searches.md#the-learner-can-also-correct-its-own-earlier-answers).
   [Settling early](../hypotheses/traced-unfinished-requests.md#closing-the-queue-early-loses-much-of-the-gain)
   cuts peak memory and latency but loses 1.36
   points. [Recomputing the same work](../hypotheses/traced-unfinished-requests.md#retaining-the-question-is-sometimes-enough)
   preserves all decisions. The [public switch](../hypotheses/traced-unfinished-requests.md#recomputing-through-the-public-command)
   saves 74.34% peak memory for 11.02% more elapsed
   time. [Wait on the earliest unanswered requests](../hypotheses/traced-unfinished-requests.md#earlier-requests-benefit-most-from-waiting)
   if only some can wait. On typed lists, [keeping
   the search open](../hypotheses/traced-unfinished-requests.md#accounting-for-the-cost-of-keeping-a-search-open)
   improves solves per call but loses at covered cost.
   The [smaller queue](../hypotheses/traced-unfinished-requests.md#sharing-the-faster-queue-with-the-control-changes-the-conclusion)
   helps both solvers. Prefer an uninterrupted search
   there. Test waiting where execution itself is costly.
2. **What makes shared knowledge useful?**
   [Combining independently trained solvers](../hypotheses/traced-merging-skills.md#sharing-beats-live-routing-at-covered-cost)
   beats routing to a specialist with more search.
   The [public merger](../experiments/traced_fragments/merge.py)
   reproduces the experimental policies. [Counts
   with request context](../hypotheses/traced-merging-skills.md#context-crosses-between-learners-that-keep-their-own-functions)
   helped even across separate libraries. [Earlier
   exchanges](../hypotheses/traced-merging-skills.md#early-sharing-helps-with-current-requests)
   helped the requests arriving during practice
   at the same limit. The benefit disappeared on
   later deployments. [Pooling the requests](../hypotheses/traced-merging-skills.md#pool-practice-when-possible)
   wins at covered cost. The advantage of exchanging
   both statistics and functions over
   independent learners depends on small differences
   in timing. Look at networks with genuinely
   different histories or limits on communication.
   [Examples plus usage advice](../hypotheses/traced-teaching-by-example.md#the-pupil-nearly-preserves-solves-but-teaching-takes-time)
   transferred nearly all the utility of a subset
   of the library on the same machine. The time to
   teach it erased the clear solve advantage. On a
   [smaller action set](../hypotheses/traced-teaching-by-example.md#a-smaller-language-recovers-most-of-the-gap-to-the-teacher),
   teaching closed 80.99% of the gap to the original
   at equal limits. After giving independent practice
   enough search to pay for that handoff, the gain
   was uncertain. [A pupil can find an order](../hypotheses/traced-teaching-by-example.md#the-order-arises-on-its-own-with-a-cost-in-competition)
   that helps it learn particular functions, but this
   failed to improve total recovery. [Removing earlier
   functions](../hypotheses/traced-teaching-by-example.md#some-lessons-depend-on-the-earlier-function)
   sometimes blocked later learning. [Rebuilding the
   whole course](../hypotheses/traced-teaching-by-example.md#losing-doubling-changes-what-the-pupil-can-invent)
   exposed a dependency that the test missed while
   holding helper functions fixed. [Counting the
   operations that worked](../hypotheses/traced-teaching-by-example.md#more-inventions-recovered-with-every-new-teacher)
   and calling earlier solutions together raised
   50.69% recovery to 76.74% for new teachers.
   The [original deployment](../hypotheses/traced-teaching-by-example.md#the-pupil-learns-more-by-counting-what-worked)
   still lost a useful operation and solved less.
   The [serial example](GUIDE.md#teach-functions-from-examples)
   reproduces the [gains in acquisition](../hypotheses/traced-teaching-by-example.md#the-ordinary-solver-learns-the-same-functions-and-saves-work)
   and saves both CPU and elapsed. [Choosing questions by simulation](../hypotheses/traced-choosing-demonstrations.md#the-exam-helps-inventions-on-average-but-loses-on-missing-basics)
   helped with the first teacher but lost to
   shuffled questions with more search on new
   teachers, 75.12% versus 75.85%. [Learning a hidden function from its callers](../hypotheses/traced-learning-from-callers.md#matching-average-recovery-without-intermediate-answers)
   recovered 55.90% with final answers alone,
   matching the average with internal answers
   revealed. [Using the recovered library on new questions](../hypotheses/traced-learning-from-callers.md#the-recovered-library-retains-less-than-half-the-gain-on-ordinary-synthesis)
   reached 74.87% against 74.33% with the same
   prices alone. The gain is uncertain and too
   small to justify the cost of reconstruction.
   [Reusing implementations inside supplied partial programs](../hypotheses/traced-learning-from-callers.md#reusing-functions-saved-time-across-teachers)
   saved time on every stream. The solve gains
   were smaller with the later teachers and
   their intervals include zero. [Removing names](../hypotheses/traced-learning-from-callers.md#reuse-survives-hiding-the-names)
   and trying every previously successful
   implementation of the right type saved
   18.08–24.96% CPU against starting fresh. The
   partial programs favor recurring functions.
   With [randomly hidden code](../hypotheses/traced-learning-from-callers.md#the-public-repair-solver-saves-both-time-and-errors),
   reuse by type gave 63.99% against 62.69%
   starting fresh, saving 4.13% CPU. Explicit
   names gave 63.81% and saved 12.94% CPU.
   The learner still needs the surrounding code.
   [Try the repair API](GUIDE.md#learn-a-missing-function-from-its-callers).
   [Teaching across languages](../hypotheses/traced-teaching-between-machines.md#a-course-pays-for-itself-on-one-translation-job)
   raised translation of compatible Python
   chains from 16.74% to 55.55% with 20.02% less
   CPU including lessons. Errors rose from 1.92%
   to 10.13%. Matched recurring sequences worked
   as well. On [traced questions](../hypotheses/traced-teaching-between-machines.md#the-original-operations-help-at-equal-attempts-but-fail-to-repay-the-course)
   only the original Python operations transferred
   at equal attempts and they failed to repay the
   course. Seek lessons that teach skills missing
   from the pupil in its own environment.
3. **Can new descriptions of familiar problems teach
   more than new problems?** [An earlier invention
   appears in the origin of 18.75% of new functions](../hypotheses/traced-inventing-small-functions.md#earlier-inventions-change-how-the-solver-expresses-an-answer).
   The comparison learner answered most of those
   requests too. The suggested removal experiment
   [lacked matched controls](../hypotheses/traced-inventing-small-functions.md#do-new-inventions-actually-descend-from-earlier-ones).
   [Withdrawing one used function at a time](../hypotheses/traced-need-for-an-invention.md#most-used-functions-are-replaceable-with-a-larger-cost-inside-a-composition)
   cost a solve in 8.22% of tests on correct
   answers, compared to 0.00% for a similar
   unused function. Most lost solves involved
   composition. [Two separately acquired functions](../hypotheses/traced-need-for-an-invention.md#a-solution-needed-two-functions-learned-from-different-sources)
   were each needed on the same request in 0.11%
   of all cases. Removing either one changed a
   correct solution to a wrong one even though
   removing either matched alternative preserved it.
   [Including the mistakes](../hypotheses/traced-need-for-an-invention.md#the-same-new-combinations-can-also-cause-errors)
   leaves the net contribution uncertain.
   [Keeping a replaceable call](../hypotheses/traced-need-for-an-invention.md#a-replaceable-call-can-still-avoid-substantial-work)
   saved 39.31% of executions on the same expanded
   answers. [Searching unused functions](../hypotheses/traced-need-for-an-invention.md#calls-save-search-where-they-appear-and-cost-search-elsewhere)
   wiped out most of that advantage across requests.
   [Predicting savings in practice](../hypotheses/traced-need-for-an-invention.md#earlier-work-predicts-gains-even-when-it-predicts-little-about-use)
   identified the problems where the ungraded
   learner gained most. The separation weakened
   [for the verified learner](../hypotheses/traced-need-for-an-invention.md#the-prediction-weakens-with-another-learner).
   [Counting parent operations](../hypotheses/traced-need-for-an-invention.md#predicting-the-loss-from-practice-alone)
   during practice did not reliably improve on
   compression as a way to anticipate those losses.
   [Teaching the shortest explanation discovered in the same search](../hypotheses/traced-recoding-solutions.md#shorter-lessons-do-not-improve-the-next-search)
   passed on tune and failed on excluded sources.
   Keep the original price targets. [Replacing one part
   of an old program](../hypotheses/traced-recombining-solutions.md#even-arbitrary-input-reassignment-leaves-new-combinations)
   misses 38.83% of the function learner's wins
   even after allowing whole answers, direct
   calls and arbitrary changes to input positions.
   At 4+ it misses 58.97%. This measures program
   structure. [Encouraging a range of operations](../hypotheses/traced-diverse-inventions.md#keeping-different-operations-fails-on-excluded-generators)
   helped on tune but the gain vanished on excluded
   generators. [Merging apparent duplicates](../hypotheses/traced-same-function.md#some-pairs-differ-only-in-where-they-do-arithmetic)
   rarely freed a slot used in a correct answer.
4. **When should the learner ignore mistakes?**
   [Corrections changed later discoveries](../hypotheses/traced-feedback-and-discovery.md#corrections-changed-the-programs-discovered-later)
   even after omitting the corrected targets from
   the final update. At 4+ steps, 57.91% became
   58.99%. Learning from all submissions during
   practice and keeping verified first answers for
   deployment reached 58.90%. [Price the complete
   job](../hypotheses/traced-feedback-and-discovery.md#extra-search-outweighs-filtering-only-at-the-end).
   Learning only from correct answers throughout
   with extra search won overall 75.14% to 74.20%
   on excluded sources. Keep the simpler estimator.
   [Substituting alternatives from the same search](../hypotheses/traced-alternative-fragments.md#equal-columns-hide-some-better-programs)
   and [judging two searches](../hypotheses/traced-agreement-across-searches.md#even-a-good-judge-would-struggle-to-buy-half-a-point)
   leave little room for gains. [Learning from
   visible failures alone](../hypotheses/traced-learning-from-mistakes.md#a-refuted-program-teaches-frequencies-but-fails-to-pay-for-practice)
   barely ties extra search. [Teaching what a
   rejected program actually did](../hypotheses/traced-learning-from-mistakes.md#relabeling-does-not-travel-to-the-typed-machine)
   failed to establish gains over counts across
   machines. [Teaching revised
   answers](../hypotheses/traced-learning-from-corrections.md#self-correction-on-past-questions-fails-to-improve-future-lessons)
   also failed on later requests even though
   the revisions improved the original answers.
   Keep the learner frozen during review.
   On [interactive training requests](../hypotheses/traced-asking-for-feedback.md#learning-still-gains-when-every-order-costs-less)
   a question after a first answer helps. Learning
   from past searches raised 72.01% to 74.87% with
   the same allowance for questions as handcrafted
   search. Updating on the corrections instead of
   the first answers failed to help at covered cost.
   [Practising on invented goals](../hypotheses/traced-practising-from-scratch.md#longer-imaginary-problems-did-not-improve-the-first-solver)
   also failed to beat simple action frequencies
   on later requests. Try asking for feedback where
   the answer might change a reusable function.
   [Predicting which examples expose old errors](../hypotheses/traced-teaching-constraints.md#the-ranker-chooses-longer-examples-for-a-small-gain)
   reached 87.27% detection at 79.26% of the original
   bytes. Random selection reached 85.40% at 61.83%.
   Keep random selection as a control for active teaching.
   Separately, [learning when to decline](../hypotheses/traced-agreement-across-searches.md#a-cheap-decision-pays-at-equal-and-higher-penalties-on-training-folds)
   can help when errors have a cost. Keep maximizing
   solves for the ordinary task.
5. **Can the learner discover cheaper algorithms?**
   [Timing an update before adopting it](../hypotheses/traced-learning-updates.md#choosing-by-cost-preserves-answers-and-pays-for-discovery)
   saved 10.06% CPU and 10.15% elapsed across
   repeated streams after discovery. This is for
   reporting after every item. If the answer discards
   information, [remembering up to two other
   quantities](../hypotheses/traced-learning-updates.md#changing-what-the-learner-remembers)
   recovered 36.67% of the contradictory integer
   functions with primitive updates. The learner
   rediscovered how to use a sum and a length for
   an integer mean. [Sharing state](../hypotheses/traced-learning-updates.md#what-happens-when-the-execution-engine-sees-the-computation)
   on a common native execution graph saved
   29.24% CPU and 28.98% elapsed on the recovered
   routines, including learning. [Keeping the rest
   unchanged](../hypotheses/traced-learning-updates.md#the-diluted-savings-cover-discovery-narrowly)
   saved 6.66% and 6.77% across the full set. [Adding the new
   loops to synthesis](../hypotheses/traced-learning-updates.md#ordinary-search-preferred-too-many-wrong-folds)
   reduced solve rate on tune.
   [Routing pair filters](../hypotheses/traced-learning-redundant-compositions.md#different-filters-offer-little-beyond-one-global-profile)
   by request features missed the work target.
   [Limiting value size](../hypotheses/traced-learning-space-bounds.md#learning-the-limit-cuts-time-and-costs-a-little-accuracy)
   saved 5.41% CPU and 4.21% elapsed but lost 0.39
   points. Reinvestment recovered most of the loss.
   [Transferring the limit directly](../hypotheses/traced-learning-space-bounds.md#relearning-the-limit-on-typed-lists-restores-solves-without-saving-time)
   lost 1.70 points on typed lists. Prefer unrestricted
   search for solve rate. [Delaying calls outside
   their previous input range](../hypotheses/traced-learning-exceptions.md#the-single-condition-does-not-improve-transfer)
   preserved past positives but lost on 4+ after refitting.

6. **What does one computation teach another?**
   [Use a program to represent its next input](../hypotheses/traced-learning-to-merge-answers.md#the-old-program-helps-on-python-procedures-too)
   and learn to combine the answers. Confirmed
   updates rose from 25.00% to 42.74% on stack
   procedures and from 30.53% to 39.47% on Python.
   All extra Python chunk rules transferred from
   the stack library were shifted sums. [A single learned
   rule](../hypotheses/traced-learning-analogies.md#one-rule-covers-the-old-python-transfers-and-a-few-more)
   for adjusting a primitive matched the explicit
   shift and covered every previous transfer. It
   offered no answers on unanswered tune requests.
   [Repairing a tree after edits](../hypotheses/traced-learning-to-merge-answers.md#what-to-recompute-after-an-edit)
   saved 22.88% CPU and 22.90% elapsed with discovery
   on routines with confirmed two-input rules.
   [Keeping the other routines unchanged](../hypotheses/traced-learning-to-merge-answers.md#tree-updates-still-pay-when-every-answer-is-requested)
   saved 6.87% CPU and 6.86% elapsed overall.
   [Runnable example](GUIDE.md#learn-to-combine-two-answers).

7. **Can the answer to a future question serve as
   memory?** [Learning which continuations to predict](../hypotheses/traced-learning-predictive-state.md#predicting-future-answers-recovers-updates-that-a-single-answer-cannot)
   raised recovery from 42.74% to 53.23% on new
   sequences over familiar integers. With new
   integers, short teacher queries preserved 53.23%.
   [Sharing differences](../hypotheses/traced-learning-predictive-state.md#sharing-differences-improves-recovery-with-less-search)
   improved extrapolation without new queries
   from 32.26% to 40.32% with 68.79% fewer
   synthesis attempts. [Allowing both kinds of
   hidden state](../hypotheses/traced-learning-predictive-state.md#predicting-a-continuation-and-borrowing-a-summary-help-different-routines)
   plus singleton answers covers 72.58% with
   perfect selection and short probes. [Expanding
   from counterexamples](../hypotheses/traced-learning-predictive-state.md#smaller-fixed-tables-compete-on-numbers-less-on-text)
   helped most for text on the Python machine.
   [A continuation that separates two histories](../hypotheses/traced-learning-nonlinear-state.md#what-the-predictions-remember)
   recovers a last item and a clock. Nonlinear
   updates gained 3.23 points over remembering
   only the answer but added no procedures to
   the prior methods. Longer streams exposed
   missing outputs from the originals.
   [Paying for learning and all original routines](../hypotheses/traced-learning-predictive-state.md#the-cost-of-answering-at-every-step)
   saved 31.93% CPU and 31.70% elapsed against
   direct execution on growing streams. [Compiling both](../hypotheses/traced-learning-predictive-state.md#the-predictive-learner-covers-more-expensive-routines)
   leaves a 17.56% CPU and 17.46% elapsed advantage
   for predictive state. The simpler update was
   slightly faster where both worked.
   [Choosing independent questions](../hypotheses/traced-learning-predictive-state.md#a-few-short-questions-suffice-on-new-integers)
   saved 94.03% of new symbol calls without losing
   any recovery. [The public planner](GUIDE.md#predict-the-next-answer-with-fewer-queries)
   transfers to Python. Check integer extrapolations
   even if they look exact. A clipped minimum failed
   at the boundary. [Paying for the question planner](../hypotheses/traced-learning-predictive-state.md#choosing-questions-also-reduces-learning-time)
   still cuts discovery by 10.21% CPU and
   10.34% elapsed. [Reusing previous teachers’ preferred inputs](../hypotheses/traced-learning-predictive-state.md#previous-teachers-can-hide-distinctions-needed-by-the-next-one)
   misses distinctions needed by new procedures.
   [Testing interactions on the current task](../hypotheses/traced-learning-predictive-state.md#tests-between-distinct-behaviors-recover-the-missed-text-rules)
   preserved text recovery with 81.64% fewer
   questions. [Time including validation on stack](../hypotheses/traced-learning-predictive-state.md#sparse-discovery-is-faster-even-after-validation-on-stack)
   fell by 23.04% CPU and 23.63% elapsed.
   [Use sparse discovery](GUIDE.md#find-which-histories-are-worth-testing)
   with an independent check. It missed a rule
   for halving a length twice. [Checking the learned state](GUIDE.md#check-the-state-before-relying-on-it)
   and refitting only on failure restored that
   rule. [Including retries](../hypotheses/traced-learning-predictive-state.md#repair-preserves-the-speedup-on-stack-and-text)
   saved 20.99% CPU and 20.72% elapsed on stack
   with grid replay, 27.56% and 27.48% on text
   with the two identities. Use full discovery
   on the numeric Python workload when time
   matters. [Growing only the missing part](../hypotheses/traced-learning-predictive-state.md#matching-the-length-of-a-failure-was-enough-here)
   matched full recovery in the query study.
   Adding all splits of a failed input saved
   16.14% of distinct questions on Python numbers
   and 52.56% on text versus a full retry. A
   random sequence of the same length worked
   about as well. [Holding lengths fixed](../hypotheses/traced-learning-predictive-state.md#a-rare-failure-teaches-more-than-a-sequence-of-the-same-length)
   revealed a large difference for rare triggers.
   [Repeating a failure](../hypotheses/traced-learning-predictive-state.md#repetition-also-teaches-a-switch-but-can-create-a-third-match)
   helped synthetic counters and switches.
   [On discovered programs](../hypotheses/traced-learning-predictive-state.md#repetition-does-not-help-the-programs-found-by-search)
   it cost more questions than sparse discovery
   on stack and text, sometimes exceeding the
   teacher's resources. Keep the sparse learner.
   [Sharing across programs](../hypotheses/traced-learning-predictive-state.md#several-programs-can-share-one-smaller-state)
   removes 69.62% of the state coordinates without
   changing the rational predictions. [Learning just
   how to read the answer](../hypotheses/traced-learning-predictive-state.md#an-unseen-procedure-can-use-the-old-state-directly)
   recovers 32.53% of excluded procedures, with
   only 1.61 points beyond combining current answers.
   [Simple statistics](../hypotheses/traced-learning-predictive-state.md#simple-statistics-explain-the-entire-python-transfer)
   accounted for every transfer to Python. [Sharing](GUIDE.md#share-a-state-across-programs)
   [cost time](../hypotheses/traced-learning-predictive-state.md#smaller-rational-state-costs-more-on-both-clocks)
   in the same engine. [Integer coordinates](../hypotheses/traced-learning-predictive-state.md#integer-coordinates-avoid-division-with-more-terms)
   narrowed the gap. Use independent states for
   speed on this workload. The learner can
   [undo an old input](../hypotheses/traced-learning-predictive-state.md#some-edits-need-no-history)
   in 44.35% of routines. [Updating only those](../hypotheses/traced-learning-predictive-state.md#undoing-the-old-item-is-cheaper-than-a-restart)
   saves 24.73% CPU and 24.55% elapsed against
   restarting them. [When every program has to answer](../hypotheses/traced-learning-predictive-state.md#undoing-helps-when-all-procedures-must-answer),
   the saving shrinks to 4.44% CPU and 4.53% elapsed
   over restarting. The full method saves 33.18%
   on both clocks against the originals. [One arithmetic operation](../hypotheses/traced-learning-to-read-answers.md#an-extra-arithmetic-instruction-helps-but-early-acceptance-fails)
   on old answers recovered 36.02% of withheld
   procedures, against 28.23% with fixed features.
   [Active questioning](../hypotheses/traced-learning-to-read-answers.md#extra-checks-help-but-random-identification-remains-safer)
   saved queries but also accepted more errors.
   [Matching feature counts](../hypotheses/traced-learning-to-read-answers.md#simple-arithmetic-accounts-for-all-transfer-to-python)
   left a gain on stack, 37.90% to 45.16%, but fixed
   arithmetic covered every Python recovery.
   [Learning an increment](../hypotheses/traced-learning-to-read-answers.md#predicting-increments-recovers-more-text-routines)
   raised text recovery from 55.73% to 61.98% with
   simple features. Of the additional updates, 75.00% needed only length or constants, and
   arithmetic still covered more than the learned
   features. Test selection across the entire population.
   [Edit example](GUIDE.md#update-an-answer-after-a-replacement).
   [Runnable example](GUIDE.md#learn-to-predict-continuations).

8. **Can the learner ask about only part of a table?**
   [Edits from small inputs](../hypotheses/traced-learning-local-changes.md#most-stack-list-answers-that-could-be-updated-needed-only-singletons)
   update 44.23% of stack list procedures.
   [Grouping by the change](../hypotheses/traced-learning-local-changes.md#grouping-by-changes-reproduces-the-learned-text-rules-cheaply)
   sharply reduces the cost of extending a rule for
   title case. [Testing on new cells](../hypotheses/traced-learning-local-changes.md#testing-predictions-on-new-rows-and-columns-catches-most-errors)
   caught most errors on arbitrary functions, but
   Python case tests escaped. [Batching and learning the change](../hypotheses/traced-learning-local-changes.md#the-learned-change-saves-more-time-after-sharing-the-inputs)
   cut CPU by another 17.01% and elapsed by 16.82%
   over batching alone on stack. Use direct execution
   for Python. [Removing the training square](../hypotheses/traced-learning-local-changes.md#learning-from-the-axes-misses-both-targets)
   preserved recoveries but rare interactions
   still escaped. Use the inferred answer as a
   proposal when a cheap check is available.

Use training-only tune for screening. For claims, pair
by generating program across orders, give the cheaper
control enough search to cover CPU and elapsed, and
separate practice paid once from reuse. Record the next
comparison in its hypothesis before running. Keep dev
for frozen comparisons and the locked test closed.

### Evidence from earlier comparisons

* [Shorter practice](../hypotheses/traced-counterexample-teacher.md#shorter-practice-beats-saving-examples-for-tests)
  reached 74.62% on excluded training groups at the
  smallest budget. Holding back half the examples
  reached 73.02%, or 72.72% ignoring the check.
  [Repeated timings](../hypotheses/traced-counterexample-teacher.md#shorter-practice-helps-with-either-source-of-feedback)
  put shorter visible and shorter verified practice
  close at 75.69% and 75.55% at the larger budget.
  [Internal tests between batches](../hypotheses/traced-counterexample-teacher.md#cheaper-practice-explains-most-of-the-gain-from-internal-tests)
  changed many practice submissions but showed no clear
  benefit over ignoring the checks at matched search.
  [Waiting until deployment to call new functions](../hypotheses/traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems)
  retains 91.46% of the gain on excluded sources, with
  no cost advantage. [Beyond old programs and single
  calls](../hypotheses/traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse)
  the gain is +0.63 points [0.07, 1.21] on excluded
  sources, +1.00 [−0.17, 2.21] on dev. [Adjacent operations
  and repeated arguments](../hypotheses/traced-inventing-small-functions.md#adjacent-operations-retain-much-of-the-gain)
  retain 86.67% of the gain, using 56.29% less numeric
  state for candidate functions. Full still wins on
  the cost rule. [Keeping learned operations intact
  when pairing neighbors](../hypotheses/traced-inventing-small-functions.md#pairing-earlier-inventions-matches-full-induction-within-half-a-point)
  reaches 75.26% vs 75.13% for full induction at
  similar cost. Peak numeric state falls 40.82% but
  final state grows 18.31%.
  [Repeating arguments or supplying
  constants](../hypotheses/traced-inventing-small-functions.md#repeated-arguments-and-constants-account-for-most-of-the-gain)
  accounts for 80.67% of the overall gain. Ordinary
  composition adds 0.94 points [0.07, 1.83] on 4+.
  [Cutting the capacity to a quarter](../hypotheses/traced-inventing-small-functions.md#pairing-neighbors-passes-the-smaller-memory-test)
  preserves the neighbor learner's accuracy within
  half a point against the original and now saves
  59.46% peak and 26.33% final numerical state.
  [On dev](../hypotheses/traced-inventing-small-functions.md#capacity-saves-memory-on-dev-but-the-accuracy-test-is-inconclusive)
  the savings hold but the interval allows a loss
  larger than half a point. Lowering capacity alone
  saves as much peak state.
  [Removing operations](../hypotheses/traced-recovering-operations.md#rebuilding-familiar-operations-leaves-a-large-gap)
  led to apparent rediscovery of 23.81% of them on
  training probes. The solve gap was still 6.87 points
  on tune at covered cost.
  [One-argument functions](../hypotheses/traced-inventing-small-functions.md#one-argument-costs-less-memory-but-misses-the-replacement-test)
  retain 82.67% of the gain but lose 0.39 points
  to full at covered cost. [Using functions only on
  inputs](../hypotheses/traced-calling-learned-functions.md#operating-on-original-inputs-retains-most-of-the-gain)
  preserves 89.33%. When limiting later uses, [keeping
  a legal continuation](../hypotheses/traced-calling-learned-functions.md#a-second-route-restores-most-of-the-loss)
  explains 70.15% of what looked like a need for
  composition. A gap of 0.65 points remains.
  [Removing unused functions](../hypotheses/traced-retiring-functions.md#a-smaller-export-with-little-change-in-compute)
  shrinks the export by 11.67% with no clear time
  saving and 0.29 points more errors.

**Does the next unit of compute buy more as learning or search?**
At a 50k deployment reference, [one practice pass and
more search](../hypotheses/traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
raise traced dev from 65.00% to **67.50%** at 5.40% less CPU
and 21.71% less elapsed time. Fixed search gets 64.17% at
a higher cost. More search also raises the wrong-answer rate
from 17.17% to 22.33%.
[Learning to search backwards](../hypotheses/traced-learning-without-requests.md#frozen-dev-transfer-with-training-charged-2026-12-25-pacific)
beat longer forward search on traced dev including training
and discovery. The highest measured dev score remains 69.50%
with the corrected student and handwritten joins. Keep the
locked test closed.

1. [Corrections](../hypotheses/traced-learning-from-corrections.md#cheaper-practice-buys-a-large-gain-at-short-horizons)
   lose to spending the savings on double the search
   at 10k and 50k on excluded training sources. Include
   [reuse](../hypotheses/traced-learning-from-corrections.md#a-longer-useful-life-changes-the-training-decision)
   explicitly in future comparisons. Its value differs
   between corrections and more extensive practice.
2. [Shortening practice](../hypotheses/traced-choosing-questions.md#less-practice-per-question-beats-the-chooser-2026-12-26-pacific)
   buys a gain over the corrected forward learner. At
   the 50k reference use 25k on every question. At the
   10k reference a random half also works well. Neither
   reliably beats multipass or justifies a learned selector.
   [Stopping at a fixed update](../hypotheses/traced-practice-horizon.md#a-fixed-stopping-batch-consumes-more-of-a-shorter-stream)
   depends on stream length. A [matched early half](../hypotheses/traced-practice-horizon.md#matching-the-share-does-not-make-the-early-prefix-reliable)
   wins only on some timing rules. With [ungraded practice](../hypotheses/traced-practice-horizon.md#shorten-ungraded-practice-before-choosing-what-to-skip),
   shortening search on all questions raises 70.06% to
   72.82% at the 10k forward budget. At the 50k two-way
   budget, 73.63% becomes 74.62%. Both use less CPU
   and elapsed. On [traced dev without grades or solution metadata](../hypotheses/traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev),
   learning functions reaches **64.50%** against 63.06%
   for price learning with more search. CPU falls 10.10%
   and elapsed 8.73%. Against handcrafted search at
   63.17%, the solve difference is uncertain.
   [At the verified learner's cost](../hypotheses/traced-practice-horizon.md#more-search-narrows-the-gap-but-does-not-establish-a-match)
   the ungraded solver reaches 76.59% vs 77.30% on
   excluded training sources. The interval permits
   a loss greater than half a point.
3. [Extra examples](../hypotheses/traced-practising-on-new-inputs.md#disagreement-does-not-transfer-as-a-selection-rule)
   help a neural learner on excluded sources, but random
   examples work about as well. The original policy wins
   76.38% to 75.45% when it spends the savings on search.
   [Substituting functions by behavior](../hypotheses/traced-choosing-reusable-functions.md#extra-matching-costs-more-than-extra-search)
   also loses to extra search, 75.79% vs 76.38%. [Shortening the last pass](../hypotheses/traced-choosing-what-to-practise.md#full-cost-after-shortening-the-last-pass-2026-12-26-pacific)
   saved 17.46% CPU and 11.79% elapsed on tune at 50k
   with no loss. After reinvestment, 73.88% became 75.95%.
   [One pass with joins](../hypotheses/traced-counterexample-teacher.md#one-pass-and-a-larger-deployment-on-excluded-sources)
   raises 75.69% to 77.30% on excluded groups, using
   [17.78% less CPU and 31.83% less elapsed time](../hypotheses/traced-counterexample-teacher.md#repeated-timings-confirm-the-single-pass-at-50k).
   The gain is [outside whole-program replay](../hypotheses/traced-counterexample-teacher.md#the-entire-net-gain-is-outside-whole-program-replay).
   With that 400k deployment budget it [beats price learning
   by 1.36 points and fixed search by 2.48](../hypotheses/traced-counterexample-teacher.md#one-pass-teaches-more-than-operation-prices)
   when each control gets a higher budget covering both clocks.
   With [repeated timings](../hypotheses/traced-counterexample-teacher.md#repeats-at-the-two-ends-of-the-budget-range)
   the 10k reference gains 5.16 points, a projected 2.58 after
   ten deployments. At 1M the benefit is mainly cost.
   At the [longer dev budget](../hypotheses/traced-counterexample-teacher.md#what-changes-with-a-long-deployment-budget)
   one pass scores 68.67% against 69.50% with corrections.
   On dev, [prices alone](../hypotheses/traced-counterexample-teacher.md#what-did-the-functions-buy)
   reach 66.33% against 67.50% with functions at the
   shorter budget. The difference remains uncertain on
   dev. For workloads with costly mistakes, account for
   both errors and unanswered requests when choosing a
   deployment budget. [Voting across policies](../hypotheses/traced-agreement-across-searches.md#voting-fixes-almost-as-many-mistakes-as-it-introduces)
   gave little improvement on these same requests.
   [Retrying only misses](../hypotheses/traced-compute-allocation.md#trying-again-only-on-misses-leaves-little-to-allocate)
   leaves too little room to improve.

**Other registered comparisons on training data**

* [Input priorities](../hypotheses/traced-learning-input-dependencies.md)
  changed little. [Sharing experience across operations](../hypotheses/traced-sharing-across-actions.md#transferring-the-method-to-a-different-machine)
  helps predict rare operations on two machines, with
  [little solve gain on typed lists](../hypotheses/traced-sharing-across-actions.md#more-accurate-predictions-rarely-change-which-typed-requests-get-solved).
  On the stack, first-try accuracy rose from 64.49% to 65.51%
  across orders. [Longer independent search](../hypotheses/traced-sharing-across-actions.md#the-independent-learner-catches-up-with-longer-search)
  closes most of the gap. [Reusing the better practice
  answers](../hypotheses/traced-sharing-across-actions.md#turning-off-sharing-after-practice-does-not-recover-the-gain)
  with independent prices does little for new questions.
  [Starting without practice](../hypotheses/traced-learning-during-service.md#starting-empty-costs-too-many-early-answers)
  loses early answers. After a short start, [one update](../hypotheses/traced-learning-during-service.md#continued-learning-beats-a-longer-frozen-search)
  beats 10% more search, 71.72% to 72.45%, with fewer
  mistakes, 5.82% less CPU and 2.70% less elapsed.
  Full preparation reaches 73.71%. [Both primitive prices
  and functions help](../hypotheses/traced-learning-during-service.md#an-update-helps-through-both-prices-and-functions).
  [New functions](../hypotheses/traced-learning-during-service.md#new-functions-account-for-most-of-the-library-gain)
  contribute 0.41 of the library's 0.46 points.
  [Learning from failed calls](../hypotheses/traced-learning-domains.md#local-rules-see-too-little-work)
  detects little expensive work.
  [Delaying by result type](../hypotheses/traced-learning-completion-costs.md)
  saves attempts but misses the CPU and accuracy targets.
* [Comparing requests directly to operation demonstrations](../hypotheses/traced-first-prices.md#similarity-predicts-useful-operations-on-both-machines)
  predicts actions before the solver sees a solution.
  [Learning how to compare them](../hypotheses/traced-first-prices.md#the-rule-travels-better-than-the-weights)
  improves later predictions on both machines when each
  learns locally. Transferring the weights fails.
  [Similarity alone](../hypotheses/traced-first-prices.md#similarity-misleads-the-search)
  increases wrong answers. [A weak prior during learning](../hypotheses/traced-first-prices.md#the-prior-helps-before-accounting-for-its-cost)
  raises 64.49% to 65.04% at equal limits. Ordinary
  learning reaches 65.40% at the covering cost.
  For new functions, [averaging the weights of the parts](../hypotheses/traced-first-prices.md#the-inheritance-rule-transfers-to-typed-lists)
  predicts future calls on both machines without keeping
  a separate context sum per candidate. It [saves 75.32%
  of numerical training state](../hypotheses/traced-first-prices.md#replacing-the-context-sums-loses-accuracy-at-50k)
  but 74.57% falls to 73.99% at 50k on excluded sources.
  [Waiting for a second use](../hypotheses/traced-first-prices.md#a-second-use-earns-a-context-estimate)
  saves 52.40% of numerical state while reaching 74.48%.
  On an [ungraded stream](../hypotheses/traced-first-prices.md#the-active-stream-changes-the-storage-decision)
  the same rule saves just 8.21% with standard features.
  [Averaging the parts](../hypotheses/traced-first-prices.md#inheritance-works-during-ungraded-learning)
  saves 52.83% to 70.67% of serialized estimator state
  while matching first answers within half a point.
  [After freezing](../hypotheses/traced-first-prices.md#freezing-the-live-estimate)
  the intervals still allow larger losses. [Tying deployed
  weights](../hypotheses/traced-pricing-compositions.md#fewer-fitted-parameters-do-not-make-search-cheaper)
  removes 32% of fitted conditional weights but increases
  search cost.
  [Sharing exact sums](../hypotheses/traced-first-prices.md#sharing-identical-evidence-helps-most-at-peak-occupancy)
  helps mainly at peak occupancy.
  [Adding functions to typed search](../hypotheses/traced-first-prices.md#a-new-branch-costs-more-than-it-buys-on-typed-lists)
  loses over four points with the mean. Simply [suggesting
  the next step](../hypotheses/traced-first-prices.md#suggestions-alone-lose-fewer-solves-than-extra-branches)
  also loses solves.
* [Waiting for agreement](../hypotheses/traced-synthesizing-inverses.md#a-live-early-check-is-cheaper-than-waiting-for-agreement)
  missed the target in live search. One check at 20%
  saved 17.32% CPU and 11.35% elapsed on the ungraded
  learner at 1M, retaining 73.88% on tune. On [excluded
  sources](../hypotheses/traced-synthesizing-inverses.md#the-cost-and-accuracy-of-checking-before-the-end)
  it saves 21.58% CPU and 14.57% elapsed at 1M, with
  76.42% falling to 76.16%. Spending the savings
  recovers little. Keep checking at the end for solves.
* [Predicting the last operation](../hypotheses/traced-learning-goal-tests.md#a-good-guess-at-the-last-step-rarely-rescues-a-miss)
  rarely rescues a miss. [Computing a key](../hypotheses/traced-learning-join-keys.md#direct-execution-is-cheaper-on-unary-operations)
  costs more than testing directly. [A new subgoal](../hypotheses/traced-solving-inferred-questions.md#changing-the-question-loses-to-continuing-the-original-search)
  loses to simply continuing search.
* [Refining the examples](../hypotheses/traced-refining-examples.md#charging-the-chooser-against-more-search)
  misses once fitting is charged. [A small active library](../hypotheses/traced-conditional-library.md#a-small-active-set-works-better-with-the-question-but-saves-little-time)
  beats shuffled choices but saves little against full.
  [Filtering expensive pairs](../hypotheses/traced-learning-redundant-compositions.md#filtering-rarely-changes-which-requests-get-solved)
  saved 5.18% CPU and 4.60% elapsed at 1M, with solves
  falling from 76.55% to 76.42%.
* [Discarded work](../hypotheses/traced-learning-from-discarded-work.md#rebuilding-on-excluded-sources)
  failed to beat shuffled labels on excluded groups in
  the first comparison. [Changing inputs and outputs](../hypotheses/traced-learning-from-discarded-work.md#repeating-the-starting-points-changes-the-cost-decision)
  helped on tune but missed the threshold once costs
  were covered. [Partial execution joins](../hypotheses/traced-joins-from-partial-executions.md#timing-coverage-in-rotated-order-2026-12-25-pacific)
  tied scrambled constraints even after rotating timing order.
* [Functions mined from all submissions](../hypotheses/traced-learning-from-mistakes.md#correct-solutions-supply-most-of-the-useful-code)
  solve 75.01% on excluded training sources against 75.03%
  using only correct solutions for that step. Limiting the
  evidence to mistakes or to an equal volume of correct
  answers gives little improvement over primitive prices.

See [saved drafts and evidence](GUIDE.md#resume-the-traced-learning-experiments).

## In flight

**Traced synthesis, December 13 handoff.** Shortest-fit selection and the stack-native waypoint oracle are registered and reviewed on branches and not run; the owner left launching them to the next agent. The pruning test for learned words ran and read "little room" (2 of 64 words dropped). The locked test split is unread. What is prepared and what waits on the owner: [the December 13 handoff](../goals/traced-handoff-20261213.md).

**Pursuing `goals/g1.md`** (Claude, from 2026-09-22). **Measurement on the current recipe is finished**, by the owner's decision of 2026-09-22: width (best-system-command (#158)), policy size (#159), search depth and data volume (clear-world-v3 (#161)) are all settled flat, and a new ladder on them needs new evidence first. **New evidence, December 8: width is not flat on the world-v3 dev half.** Beams 64 → 512 solve 11 → 17 of 258 (net +6 at 7.6× the executions); b1024 solves 19 at 15× (+2 over b512, under the bar, so width flattens past b512). Depth and policy size stay flat there ([settled-ladders-on-graded-dev](../hypotheses/settled-ladders-on-graded-dev.md)). That work is on `main`, with #157's state cap and inner-frames (#160) E1. The one command, `uv run python -m wandering_light.solve TASKS`, runs `BEST` (`wandering_light/solve.py`): `staged-s0-e3` of staged-witness-reauthoring (#155) at Hub revision `e5a0b139`, beam 64 x depth 48, guard `both`, solved-program library on. It solves 1 of 44 world-v3 eval tasks.

**The build has started: a search that decomposes the witness.** The first registered prediction ([segment composite](../reports/segment-composite-20260922/README.md)) put the lever inside quotation bodies, not between them. On the lowest-deficit policy we have, the world arm `1m-s0-e5`, bodies carry 79-82% of the deficit. Resetting the beam's budget at closed states is predicted to add +1 of 45 v4 witnesses and +0 of 44 world-v3, so it was **not run**. So stage 1 was **inner-frames (#160) E2's first gate**, and it came back **WEAK, as registered** ([report](../reports/frame-gate-20260922/README.md)).
- Showing a policy the frame its combinator feeds a body cuts calibrated defined-body deficit 14% on v4 (0.862) but moves clears only from 12 to 13.
- The frame helps most at one open level (0.62 on v4). Stacked labels cost more as nesting deepens.
- Under the prior's commitment charge, free defined bodies clear only 23 of 45. Campaign 2's learned ranker lifts that to 33, against 36 with commitment free.
- **Campaign 2, approved by the owner 2026-09-22, read as registered** ([report](../reports/frame-campaign-2-20260923/README.md), [results on #160](https://github.com/abhishekraok/wandering-light/issues/160#issuecomment-5792390649)): the oracle reads BETWEEN, the ranker meets its target, and stacking is UNCLEAR.
  - **A learned ranker makes each `[`'s label cheap.** It charges a mean 0.37 nats against the prior's 1.24, and 1.3-1.5 per v4 witness. It does not price hole searches or sub-spec inference.
  - **A supplied exit frame helps the body policy little where the deficit is.** On 7+ op bodies it adds nothing at matched LR. The policy misses a last op that frame and exit determine uniquely: 0.53 of the world arm's deficit.
  - **Body cost is exposure, not per-op difficulty.**
  - **Clears compare arms and do not forecast coverage:** the solver verifies the same 12 of 43 cohort behaviours ranking raw or calibrated.
- **Checks after campaign 2, approved by the owner 2026-09-23** (the advisor's Codex [design review on #163](https://github.com/abhishekraok/wandering-light/issues/163#issuecomment-5792202085) argued sub-spec derivation is the hard part):
  - **The body-cost diagnosis is partly the authors' style.** `BEST`'s own programs on the behaviours it solves spend 0.24 of their deficit in bodies, against 0.88 for the authored witnesses (solver-program-rescoring #165).
  - **Short-body programs exist for all 25 unsolved cohort behaviours,** 22 of them genuine, median 67 ops, segments up to 13 ops. `BEST` clears none of them under any decomposition (short-body-authoring #167).
  - **Each policy is fluent in its own training style, even on behaviours it never saw:** about 0.4 raw nats per op, against 4-5 times that in the other style. `BEST`'s cost on these programs is mostly style mismatch.
  - **The perfect-decomposition pilot is dropped:** under a 4-atom cap a body is brute-forceable, and the cost is top-level glue.
  - **The encoder can name the op between two states, given enough one-step data** (inverse-dynamics-probe #166, INCONCLUSIVE at 0.962 for 1M triples). An explicit comparison feature makes it data-efficient and reaches 0.994. Campaign 2's last-op miss was mostly training data.
- **Short-segment-campaign (#168), approved by the owner 2026-09-23, is done and reads NEITHER** (see the row above).
  - It re-authored the train data to short segments, trained a comparing encoder, and searched with a segment-reset beam.
  - The owner stopped after it. The next campaign starts in a new session from [the handoff](../goals/g1-handoff-20260925.md).

**The Codex janthu campaigns of 2026-10-02 to 2026-10-15 are off `main`,** on branch `ps-worker`, by the owner's decision of 2026-10-16; their numbers are one section of RESULTS_DETAILED and none changes a claim above. Two are pre-data and parked: score-gap-feasibility (#180), whose verifier-authoring job timed out on 2026-10-03 with no result, and root-map-first (#186), which cannot pass as registered because none of its 24 panel tasks fits the template.

Also open, none started: world-v3 staged the way #155 staged v4; what training-data-sources (#118) does after step 3, with world-plus-v4-policy (#134) and keep-below-ablation (#136); the ~127 behaviours left in the sampler-passing pool; the highways programme (#94, #96, #98, goal #99); and the unrun `mixed` arm of hindsight-subtargets (#152). Also parked on the owner: M4 of novelty-reduction (#171) is unregistered, with two decisions open beyond those on the issue (re-register the readout as fixed-share certified-reachable, the only readout that tracked capability; whether the E head stays at all, given that the uncertainty score ranks misses at least as well), and the fix for stack-machine-quotation-growth (#172), which since 2026-12-06 has a second route through integer size. Two follow-ups from codex-exec-effort-curve (#123) were raised and never filed: a held-out count scaled to output entropy, and astra on `stack_pbe_world_v1` as the matched authorship test.

Six designs were set aside after exploratory, unreviewed probes on 2026-09-20: [report](../reports/learning-algorithm-brainstorm-20260920/README.md). Revisit when new evidence or a changed design alters their premises.

(Session note, 2026-09-22: `~/.claude/history.jsonl` logs only CLI prompts on this machine, so it cannot show that no owner input was lost in a Desktop session; the transcript's queue records can.)

## Superseded

* **2026-12-30.** The short and long probes
  caught every incorrect prefix update on the
  original audit. [New histories](../hypotheses/traced-merging-updates.md#matching-local-operations-is-insufficient-on-mixed-inputs)
  refute extending that observation to all
  inputs, even within a previously tested alphabet.
  Recheck the deployment workload.

* **2026-12-27.** The [earlier lesson removal rates](../hypotheses/traced-teaching-by-example.md#some-lessons-depend-on-the-earlier-function)
  let a delayed lesson call its own saved answer. Use the
  replay excluding that action in every round. This affects
  the removal diagnostic only. The original teaching runs
  and all deployment scores are unchanged.

Claims that were stated confidently and are wrong. Recorded here so a
correction lands in one place instead of being chased across comment threads.

- **2026-12-21, verifying a backward path on typed lists.** A matching search key can hide dictionary insertion order. Since `d08526e` the solver [replays the suffix on the state at the join](../hypotheses/learning-to-undo-search.md#replaying-at-the-meeting-point) and charges it. Repeating the experiments preserved all paths and scores. The timing above is from the corrected solver.

- **2026-12-20, 6.3–7.2 points on traced dev at 20 ms per task.** The 20 ms outer deadline held, but the internal forward and final deadlines used different precision. This could leave different shares of the clock for joins. The corrected comparison gained 5.8–6.7 points. [Correction and repeat](../hypotheses/traced-fragment-search.md#correction-to-the-20-ms-comparison-and-repeat-plan).

- **2026-12-11, scope of the frozen I/O front-end verdict.** The archive decision applies to the fit-only bank on the skeleton-disjoint cohort, where low bank coverage and CPU contention limited what the comparison could establish about ranking. [Verdict on semantic-program-embeddings (#189)](https://github.com/abhishekraok/wandering-light/issues/189#issuecomment-7642329336)

- **2026-12-12, "self-mined words reach 29.2% of traced dev, level with or above the 133 authored macros (25.5%)"** (the learned-library-words row, same day). The 29.2% and the gain over no words stand. The lead over the authored macros was an artifact of the 1.5 s budget and machine load: at equal search work the authored macros are 8 and 15 tasks ahead, a difference the paired test does not resolve either way. [Record](../hypotheses/learned-library-words.md).

- **2026-12-07, "Tracing a library's own tests gives single calls, not programs"** (the trace-library-data (#204) row, 2026-12-06). True of what was traced, and not the owner's question: tracing meant saving the intermediate values of reference solutions. Done that way it gives tasks at every length. [Record](../hypotheses/traced-library-data.md)

- **2026-10-30, "your requested mapping is implemented"** (semantic-program-embeddings (#189)). Overstated: I/O contrastive positives use behavior-group identity, not execution satisfaction of each sampled I/O subset. Different groups can both fit an ambiguous subset yet be treated as negatives; frequency and impact are unmeasured. The measured retrieval results stand.

- **2026-10-16, "the stronger solver overstates ~4x as much, so holding examples back is worth more as solvers improve"** (the v3 language-model row, and "the held-out protocol is worth more the stronger the solver" on the v4 `codex exec` row). The aggregate gap is coverage: conditional on fitting the shown pairs, terra memorises 3.1% (12/389) against BFS's 7.1% (3/42) on v3, and on the 142 v4 tasks BFS fits astra memorises 17 against BFS's 22. Stronger solvers reach more tasks with weak held-out sets. Held-out examples still matter; the reason is output entropy (the shown-count row), not solver strength. [Numbers](RESULTS_DETAILED.md#shown-pair-count-and-memorisation-astra-low-on-the-full-v4-eval-split-123).

- **2026-10-16, "behaviours solved by a program found nowhere in the arm's own training text fall from 8.3 to 4.3"** (the staged-text row, staged-witness-reauthoring (#155), 2026-09-20). The reference moved with the arm: `drop_last`, `increment_each`, `negate_each`, `rotate_left` and `sum_negative` are solved by the same string in fused and staged, and only the staged text contains it. Against one fixed reference (the union of the fused, re-fused and staged texts) novel behaviours are level, 4.00 / 4.67 / 4.33 for fused / re-fused / staged. The "one behaviour gained by composition" is also verified by the re-fused control in 3/3 seeds, as are `count_in_range` and `all_positive`. Staging's gain remains retrieval; it does not cost assembly. `experiments/staged_novelty_fixed_reference.py`.

- **2026-10-16, "six of the nine epoch-4-to-6 cells lose behaviours to shortcuts and none gains any, so the graded-verified gap is all shortcut-finding"** (the late-epoch row, epoch-selection-in-behaviours (#154)). Shortcuts already appear at epochs 1-3 (3 of 9 cells), so late training adds shortcuts rather than starting them; and "none gains any" holds by construction, since every verified behaviour is also graded. Also qualified there: the CE-selection penalty shrinks with training data, 0.61 / 0.72 / 0.85 of the best fixed epoch at 314k / 358k / 429k fit rows (0.65 / 0.87 / 0.92 of epoch 3).

- **2026-10-16, "RND and count novelty rank at the base rate" and "on archive rollout-origin pairs the ridge P is no better than distance"** (the M2/M2b row, novelty-reduction (#171), 2026-09-24). Count novelty is 1.0 on every test pair in all three seeds by construction, so it was never a ranking. The rollout-origin caveat was seed 0's: in all three seeds the cheap logistic beats the ridge P on those pairs (0.528 / 0.551 / 0.582 against 0.561 / 0.560 / 0.599 log loss), so the probe's win does not hold on rollout-origin pairs. From `reports/novelty-reduction-20260924/m2b-s*/report.json`.

- **Saved `witness_cuts` are genuinely closed states** (the archive guidance in [the September handoff](../goals/g1-handoff-20260925.md) and the old `closed_cuts` / `archive_train` docstrings). A cut is a top-level combinator event and can leave code inside lists: 2,268 cuts over 428 train tasks are not closed (O1-A, branch-and-check (#164), 2026-10-02). Replay the prefix and check closure on every shown example.

- **"E's training target is noise, and E's mid-bin miss rate comes from a
  narrow Wilson interval"** (my M2 read on novelty-reduction (#171),
  2026-09-24). The P head fit on partition 0 had overfit: its Wilson misses
  are P error, and a perfect P would miss at most 7% of pairs in any hit bin. A
  ridge P on the same features left E a learnable target. In M2b, E ranks
  misses at 6–10% among its most confident 5%, against a 29–30% base.
  [Correction](https://github.com/abhishekraok/wandering-light/issues/171#issuecomment-5823122581).

- **"Only 5 of 45 v4 eval witnesses are within `ln 64` while the system grades
  18 behaviours, so the search finds other, easier programs"** (the
  clear-world-v3 (#161) row above, its report and ledger section,
  2026-09-22). The count used raw logit gaps, and the pinned policy is not
  calibrated on flat v4 witnesses. One temperature fitted on the v4 holdout,
  under the machine's legal mask, gives **T = 2.597** (validation CE
  2.644 -> 1.787). Calibrated, **11 of 45** are within budget, and the median
  per-step deficit is **0.71**, not 1.84. On world-v3 it is 1.61, not 4.19,
  and 1 of 44 is within budget either way. About half the gap put down to
  other programs was over-confidence. The `ln W` law assumes calibrated
  probabilities, so every deficit quoted before this entry is a raw gap at
  temperature 1. Both policies measured so far are over-confident (the world
  arm `1m-s0-e5`: T = 1.564, so its 0.66 and 0.457 are 0.42 and 0.29), and
  those figures overstate the calibrated deficit. Temperatures are from
  `experiments/frame_gate.py`'s `fit_temperature`.

- **"Quotation bodies are short, so the top level binds, and the build's
  first stage should be segment-reset search"** (my own messages to the
  advising session, 2026-09-22). Bodies are short in *macro tokens* (median
  3-4), and the composite built on that was priced at 0.66 nats per step. That
  figure is the world arm's deficit on world-v3 eval over base ops, applied to
  macro tokens and to v4. It moved the planned first stage to segment-reset
  search. Charging each witness the actual per-step deficit of a base-op policy
  ([segment composite](../reports/segment-composite-20260922/README.md))
  reverses it. Bodies carry 79-92% of the deficit, and the costliest
  sub-search is a body in about 70% of witnesses. Segment-reset is predicted
  +1 of 45 and +0 of 44 and was not run. Stage 1 is inner-frames (#160) E2.

- **"At world-v3's median length the per-step budget is 0.028 nats against a
  measured 0.075, so the only term that can move is `L`, and shortening to
  macro form would bring it within reach"** (my own
  [clear-world-v3 (#161)](../../issues/161) comment, 2026-09-22, within the
  hour). The budget arithmetic is right and the deficit was borrowed from the
  wrong corpus: 0.075 is what staged-witness-reauthoring (#155) measured on
  witnesses the policy was **trained on**. Measured on the eval witnesses the
  law was being applied to, the median per-step deficit is **1.84 nats on v4
  and 4.19 on world-v3** — 25 to 56 times the number I used. Shortening `L` to
  the macro form's 28.5 tokens leaves it **28.7× over budget**, so that
  conclusion does not follow. The deeper error was treating deficit along an
  authored witness as difficulty of a behaviour: the same system solves 180 of
  300 v4 tasks while only 5 of 45 v4 eval witnesses are within budget, because
  the search finds other programs. The empirical depth ladder in that comment
  (8× depth, 25.6× clock, zero extra solves) is unaffected.

- **"Quadrupling the beam adds verified behaviours and loses none"** (the width
  row above, from [solved-program-cache (#151)](../../issues/151), 2026-09-19;
  the measured ladder was 8x, 64 -> 512 in three doublings, not quadrupling).
  True of the eight cells it measured (four widths, cache on and off) and stated without that scope. Verified behaviours
  are not monotone in beam width: on the staged checkpoint that
  [best-system-command (#158)](../../issues/158) pins, the ladder runs
  16 / 16 / **18** / 17 library-off and 16 / 16 / 16 / 17 library-on.
  `all_positive` is verified at beam 64 and 128 in both arms, lost at 256
  library-on and at 512 library-off; the library-on count is flat at 16 because
  `pair_floor_averages` takes its place. The mechanism is in the search itself
  (`stack_beam.py:334`): the beam returns the
  **first** fitting successor it meets while expanding a layer, before the layer
  is scored at all, so a wider beam
  enlarges the fitting set at every depth and can reach a shortcut that sits
  above the genuine program. `all_positive`'s shortcut is 22 ops against a
  genuine 23. #151's numbers stand; the generalisation does not.

- **"Length is the only lever the `ln W` arithmetic permits, so search width is
  exhausted"** (my own [clear-stack-pbe-v4 (#99)](../../issues/99) comments,
  2026-09-19; it voided 13 of 28 refutations I made on that basis). Beam 512
  measures **+4 verified behaviours over beam 64, losing none**. The error was a
  unit slip: I converted a x4 width step (`ln 4` = 1.386 nats, a *total* over the
  whole witness) into "0.33 extra depth" using a 4.2-nats-per-depth figure
  measured on 5-8 op witnesses, where one depth *is* one op. On a 16-op witness
  the same nats raise the *per-step* allowance by a third. The underlying
  arithmetic still favours length — `ln W` is spent once over the whole witness,
  so each doubling of W buys 0.69 nats total — but "exhausted" was wrong.

- **"Excluding a leaky-sampler behaviour by name is a good enough stand-in for
  verification"** (the `behaviours*` column of
  [solved-program-cache (#151)](../../issues/151), 2026-09-19). Draw-testing
  contradicts it in both directions at beam 512. `bounds_cover_list_flag`, which
  the column excluded by name, finds a **genuine** 46-op program distinct from
  the 46-op shortcut it also finds — the row above already recorded a verified
  46-op program for it under #136, so the name-filter was discarding a solve the
  file itself vouches for. And `aligned_matches`, which that column let through
  as an ordinary behaviour, is a shortcut, exactly as the `aligned_matches` row
  and [aligned-matches-sampler (#141)](../../issues/141) already record. Neither
  verdict is new; what is new is that a name filter gets both wrong. Report
  verified behaviours, not name-filtered graded ones.

- **"Model selection on a search proxy is worth 1.89x behaviours"**
  ([epoch-selection-in-behaviours (#154)](../../issues/154), 2026-09-19). Wrong
  counterfactual: I compared validation-CE selection against an oracle, but the
  real alternative is a fixed later epoch. On verified behaviours CE picks 6.00
  of 43, the best fixed epoch reaches 11.00, and the oracle 11.33 — so a proxy
  has **+0.33 behaviours** of headroom, not 5.7. The registered prediction that a
  proxy would pay for itself is withdrawn. Separately, that issue's tables were
  **graded** counts read against `STATUS`'s **verified** ones, which is why its
  per-seed peaks disagreed with the row above; and the epoch it recommended
  fixing on moves from 5 to 3 once shortcuts are excluded.

- **"Every verified solve is ≤ 12 ops, so this policy has not been shown past
  BFS's 5-op wall by more than the 12-op `min_pair`/`drop_last`"**
  ([compute-optimal-mark-28 (#101)](../../issues/101) row and `RESULTS.md`,
  2026-09-09). It was wrong even for the checkpoints #101 searched: its 10m seed-1
  checkpoint (epoch 2) solves `capped_sum` with a 22-op program, the one the
  2026-09-09 entry below left unreplayed, and that program passes the 10,000-draw
  check of [world-plus-v4-policy (#134)](../../issues/134). Beyond that,
  best-validation selection stopped every #101 arm at epoch 1 or 2. #134 retrained
  the 1m arm on v4 alone (seeds 0 and 1 byte-identical to #101's W&B artifacts
  `mark28-policy-1m-s0:v0` and `-s1:v0`) and searched every epoch: validation CE
  rises after its minimum at epoch 1 or 2, while verified solves on the 300-task
  cohort rise from 48 / 63 / 46 at the selected epochs to 94 / 77 / 90 at epochs
  4 / 3 / 5. From epoch 3 all three seeds verify the 31-op catalogue witness of
  `shared_value_occurrences`, and seeds 0 and 2 the 40-op witness of `count_in_range`
  at some epoch. On this corpus holdout CE bottoms before search peaks for v4-only
  training, so a data comparison selected on it confounds the data with training
  length.

- **"First verified solves past 20 ops for any `mark-28` policy"** and **"world data
  supplies the join"** ([world-plus-v4-policy (#134)](../../issues/134) report drafts
  on PR #135, 2026-09-12/13), and **"Containment of v4-eval witnesses in world
  programs does not explain the gain"** (the #134 hold comment). All three read
  best-validation checkpoints taken at different epochs. v4-only reaches the same
  21–40 solves at epochs 3–6, and at matched epochs the solve difference is
  `keep_below`, one of the 5 contained behaviours.

- **"Neither [walk measurement] shows that any directed mechanism reaches
  further; that is assumed by the macro-op and learned-policy programmes, not
  established."** True on 2026-08-27 and false two days later: the v3 language
  model baseline (2026-08-29) reaches past the BFS wall, and the row was never
  revisited. Corrected in place under "What is true now". (First written citing
  the `mark-28` policy's 44-op solve as a second witness; that solve is a
  shortcut, next entry, so the learned-policy half rests on the 12-op
  `min_pair` solves and the language-model half on v3.)

- **"A 44-op solution to a 92-op witness — past BFS's 5-op wall"**
  ([compute-optimal-mark-28 (#101)](../../issues/101), its report, and this
  file's rows, 2026-09-03). Replayed 2026-09-09 while building the stack
  debugger ([stack-rollout-debugger (#115)](../../issues/115)): the 2m seed-1
  program conses the two bounds onto an `ifte` body, `map`s it over the list
  and then keeps only the **head element's flag** (`uncons swap drop`), so
  `[ (1 100) 0 5 ]` answers 1. The 10m arm's 28-op `all_positive` returns the
  list **minimum** (`[ (3 4) ]` answers 3). Both pass all 8 held-out examples,
  so `bounds_cover_list_flag`'s and `all_positive`'s samplers leak like
  `aligned_matches`'s (rerun-baselines-v4, #85). The campaign's numbers stand;
  what it shows the beam reaching is 12 ops, not 44. The 10m arm's 22-op `capped_sum` is unreplayed; its program passes the 10,000-draw check of world-plus-v4-policy (#134), 2026-09-13.

- **The committed stack corpus, `stack_pbe_v2.jsonl.gz`, is deleted** as of
  2026-08-28, along with `stack_corpus_scope.py`,
  `recertify_stack_machine_cost.py`, `stack_machine_baseline.py` and the tests
  that read it. It was 1,857 *programs* over **17 distinct input sets**, handed
  a quotation to the solver in 680 of them, and built none. Nothing derived from
  it is quotable, so keeping it invited accidental citation. Recover it with
  `git show 28e9518:wandering_light/evals/data/stack_pbe_v2.jsonl.gz` -- the
  history is intact, and `reports/stack-machine-basis/` and
  `reports/mark-28-corpus-20260828/` still describe what it contained. **The
  stack machine itself, its three bases, and every substrate measurement are
  unaffected** and stay. The replacement is `stack_pbe_v3.jsonl.gz`, generated
  behaviour-first; see the row above. Nothing measured on v2 carries over to
  it.

- **"BFS solves 75.2% of the stack corpus at a 10,000-node budget."** The
  number is real; what it measures is not what it was quoted for. That corpus
  builds no quotations, is 55.3% stack rearrangement, and draws on **17
  distinct input sets** across 1,857 tasks. So the figure describes search over
  an enumeration of programs from seventeen starting stacks, not PBE solve rate.
  Every stack-side solver number inherits this. Substrate measurements do
  **not** — branching, identity, fuel and the `wl-core-v1` cost comparison are
  measured by expanding from four fixed roots or from the ops themselves, and
  never read the corpus. See `reports/mark-28-corpus-20260828/` and
  [stack-corpus-no-higher-order (#59)](../../issues/59).

- **“Re-certifying the 101 loop tasks under Kt changed 0 labels, 0 bits.”**
  We withdrew the claim that this tested loop programs in general. The count
  stands. The verifier selected witnesses containing `map`, `fold`
  or `filter` across eight input tuples. Of the 101, 95 came from the three
  families that supplied quotations. The measured score charged one bit per
  op, so one extra op needed a greater than twofold fuel reduction to win.
  The earlier 26-fold threshold assumed a different token price. Generalization to
  programs that build quotations remains open. [Experiment and evidence](../hypotheses/path-certification-with-fuel.md)

- **"A richer basis will make the stack corpus more expressive."** The premise
  of adopting `mark-28`. Measured and false: at depth 5 the combinator share
  moves 6.7% -> 7.0% for 10.5x the generation cost, at depths 2-4 the corpora
  are *identical*, and 59 of the 61 quotation builders never execute what they
  built. Tasks are certified **shortest** and the families supply quotations, so
  a built quotation can never win — the generator selects against the
  construction the basis was extended to allow. **The lever is the generator,
  not the op set.** Scope note: this is a statement about the *harvesting*
  generator, and it does not license "`executable-26` is enough". Once the
  generator stops supplying quotations, `executable-26` reaches no executable
  quotation at all and `mark-28` becomes the floor rather than an upgrade —
  see the v3 rows above.

- **"Forward generation cannot produce problems that defeat forward search."**
  False. Generation pays `b^d` **once per root**, offline and amortised — 109
  minutes for all of `deep-corpus-v1`. Search pays it **once per task**. So a
  corpus can be generated at a depth per-task search cannot afford.
- **"BFS cannot solve 12.5% of `deep-corpus-v1`."** It is a depth cap, not a
  wall. The curve is a step function; the missed 12.5% is exactly the
  distance-8 tasks under a depth-7 search. What is true is that finding them
  costs a depth-8 sweep, ~6x the 60 s depth-7 failure.
- **"`wl-core-v1` is a near-trivial composition monoid"** (#42's premise).
  Measured, it generates new behaviour at 5.77x/op against the stack machine's
  5.87x. What the evidence supports is that its *corpus* was trivial.
- **"A lookup table on `(input type, output type)` is as good as a learned
  policy."** True only at the *first* action, and only because
  `deep-corpus-v1`'s roots exclude `int`/`str`/`float`, which makes the input
  type rare and the type mask unusually strong there. One op inward the mask
  widens from 9.50 to 18.41 of 118 and the encoder beats the dict by 16–25%
  on rank at both ends. Relatedly, **"type masking is worth ~3.9 bits"** is the
  first-step figure; the steady-state value is ~2.7 bits at the front and ~2.3
  at the back. See `reports/policy-probe-depth-20260825/`.
- **"The back is not uniquely learnable; it is *uniformly* learnable, and the
  front joins it one step in."** Measured with an encoder that could see the
  target, this is wrong. The published back numbers (top-1 41–43%) were held
  down by truncation, which starves the target end and so penalises only the
  probe that has to produce it. Un-truncated, the back reaches **60–71% top-1
  against the front's 32–48%** — a gap wider than the `k = 0` figure that was
  discounted as an artifact, not narrower. What survives is that the *mask-width*
  story is a first-step artifact; what does not is the inference that the two
  ends are comparably learnable. See `reports/policy-probe-untruncated-20260827/`.
- **"The autoregressive solver is finished on this substrate."** Overstated
  after run 1. A stronger pretrained SmolLM2-360M also remained 0/12 at every
  distance 5–8, which supports the bounded conclusion for this locked
  completion-only pretrained SFT protocol. It does not settle random-init
  training or other objectives; #54 is the scratch follow-up.
- **"Runs 1 and 2 used random initialization."** False. Both call
  `AutoModelForCausalLM.from_pretrained`; neither is scratch evidence.
- **"The 360M arm's failed gate stops the feasible 10M and 125M arms."**
  Superseded by a per-arm launch instruction on
  [build-deep-corpus-v2 (#54)](../../issues/54). Both feasible arms went on to
  complete their pilots and finals. Note this entry previously recorded the
  *opposite* correction; the three-arm lock was real when written and was then
  lifted.
- **"Completed 10M and 125M training means the scratch comparison is
  complete."** False, and it is the one that matters. The weights no longer
  exist locally or as W&B artifacts, validation never sealed, and the frozen
  test was never opened, so no solve rate exists at any distance. Training
  running is not the same as a result surviving.
- **"The deferred 360M arm fits by getting its own night."** False under the
  frozen protocol: its measured 17.333 h projection exceeds the hard 16 h cap.
  It needs a newly frozen LR-selection protocol with fewer pilots, or a changed
  compute limit; rescheduling the same workload changes neither.
- **"The TypedList eval harness is retired."** Reverted; nothing was deleted.
  `deep-corpus-v1` is the hard corpus and it lives on that harness.

## Where things live

- [hypotheses/](../hypotheses/) — primary record of research questions, attempts, outcomes and supporting evidence
- `docs/RESULTS.md` — headline numbers; `docs/RESULTS_DETAILED.md` — historical measurement tables
- `docs/GUIDE.md` — installation, tests, project layout, usage, evaluation, training, data credits
- `docs/metrics.md` — how cost and success are measured: units, cost to clear (the objective), its AUC solve-cost slice, the Kt bridge, calibration constants
- `wandering_light/program_embedding.py` — program/I/O vectors and a persistent nearest-neighbor index; [report and usage](../reports/program-embeddings-20261024/README.md)
- `wandering_light/stack_machine.py` — the machine
- `wandering_light/stack_machine_corpus.py` — PBE corpus generation, certified by BFS depth
- `docs/stack_machine_explorer.html` — keyboard-driven explorer, self-checks against the Python core
- `wandering_light/rollout_debugger/` — the interactive rollout debugger; `cli.py serve` runs it
- `wandering_light/stack_debugger/` — the same for the `mark-28` beam on `stack_pbe_v4`; `cli.py serve --port 8010`. `serve --traced` serves `stack_pbe_traced_v1` dev under `solve.BEST`'s checkpoint and state cap instead; the atlas links each task to it
- `reports/` — every measurement, one directory per run
- `experiments/` — the scripts that produced them
- `checkpoints/` and `.drafts/` in the main checkout — gitignored run directories and scratch that reports cite; UltraDesk only
- Published pages (GitHub Pages, assembled by `.github/workflows/deploy-stack-pbe-overview.yml` on a push to `main`): <https://abhishekraok.github.io/wandering-light/> is the `stack_pbe_v4` overview; `stack-machine/` is `docs/stack_machine_explorer.html`; `run-comparison/` is `reports/stack-pbe-v4-run-comparison-20260913/index.html`; `basis/` is `reports/stack-machine-basis/what-the-basis-reaches.html`. The debuggers, the graph explorer and the dashboard need a local server and are not published.
- Owner-facing explainers (claude.ai artifacts): Staged Witness Stepper for #155, https://claude.ai/artifact/U24qR8VcCyE2cAvikWkdUK; Where-Routes-Meet for #164, https://claude.ai/artifact/X6jnExYmg6oP4fKuM6EtF2; Submarine Log for novelty-reduction (#171), https://claude.ai/artifact/3qVqMmsq3WCRnSnptKgPze; Traced Values Atlas for traced-values-dev-set (#207), https://claude.ai/artifact/BvUtKQouYy2Gn999QHv9pU (a 120-task dev sample; rebuild with `experiments/traced_values/beams.py`, then `atlas.py`)
