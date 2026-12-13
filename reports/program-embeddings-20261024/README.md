# Program / I/O embeddings

![Hidden-verified solves and total wall time on the fixed 120-task comparison](pbe.png)

**No detectable benefit, with a coverage ceiling.** Archive this I/O front end for the fit-only bank on these skeleton-disjoint tasks. The bank held a correct program for only 4–6 of 120 tasks (four confirmed, two unresolved). Even perfect lookup with I/O's observed fallback solves would miss the registered three-solve gate once paired uncertainty is included. I/O solved 5/120, all through fallback. BEST alone and shortest-first plus BEST each solved 6/120. All four programs selected by I/O matched the six shown pairs and failed hidden grading. Those four early exits saved 4.07 s against BEST, more than the entire 2.98 s difference. On the five shared solves, I/O returned exactly BEST's programs and took longer every time (median extra 113 ms).

**Keep program-to-program retrieval separate.** The corrected encoder retrieved alternate implementations in the top ten 70.0% of the time on 65 held-out behaviours. The historical syntax comparisons below still support that use.

## Frozen I/O utility, 2026-12-11

**Bank coverage and conditional retrieval.** Of 1,219,920 task–program checks, two timed out on different tasks. On the four confirmed cases, shortest-first returned a verified match on **2/4** and I/O on **0/4**, an uninformative contrast (two-sided Fisher exact p ≈ 0.43, treating the counts as unpaired). I/O completed all four rankings and placed no verified match in their top tens. Its top ten did contain a program fitting the shown pairs on **3 of the 13** tasks with a shown-pair match in the bank.

**Scope.** The split excluded tasks linked to an embedding record by template, witness skeleton or ID, so retrieval had to find alternate implementations. The cohort included one behaviour per fresh component, the 60 shortest witnesses (2–26 operations) and 60 sampled from the rest (45–385). All solves were in the short group. Each task had six shown pairs and 15–435 hidden pairs with disjoint inputs (23,302 hidden pairs in total). BEST kept its own initially empty cache in each arm. Each of the six arm orders occurred 20 times. The model and task payloads stayed fixed.

**Paired uncertainty.** Against BEST, I/O gained 0 and lost 1 task, a net −1 with a 95% paired bootstrap interval of [−3, 0]. Against shortest-first, it gained 1 and lost 2, net −1 [−4, +2]. Its total wall time ratios were 0.977 [0.938, 1.014] and 0.963 [0.914, 1.011]. The keep rule required a clear gain of at least three tasks or at least 10% less time with no solve loss against both controls. The time clause credits fast exits that fail hidden grading. If reusing the rule, credit time savings only for hidden-verified answers. These intervals describe task resampling within the two strata, conditional on the observed order and machine load.

**Time accounting.** All 360 attempts had a 1 s wall-clock answer deadline. The host had 16 logical CPUs and `timing-meta.json` recorded launch load averages of 42.2/34.5/28.8. The bank audit (18:00–18:24 Pacific) overlapped the timed pass (18:02:43–18:10:31), departing from the registered serial timing. Contention reduced the work that fit in the deadline across all arms. Arms ran back to back within each task and each order was equally frequent, so their exposure to contention was roughly comparable. The timeout handler and cleanup ran past the deadline on some calls and count toward total time. Clipping each attempt to one second gives ratios of 0.973 and 0.983. Discounting the BEST-only solve at 999.53 ms ties I/O with BEST alone. Against shortest-first, I/O lost the two bank solves and gained one fallback solve. No timing repeat. No unknown final grades.

Each lookup had a 100 ms deadline within that second, including query encoding, ranking and verification where applicable. Shortest-first hit that limit 118 times and I/O 116 times. I/O completed 115 rankings (median 25.6 ms when complete). Median numbers of programs checked were 387.5 for shortest-first and 19 for I/O. Offline construction took 0.15 s to deduplicate and sort and 0.40 s to parse the bank. Building the frozen index added 45.83 s (0.10 s to load weights, 43.95 s to encode and 1.77 s to save).

[Registration and decision rule](../../hypotheses/program-embeddings.md#frozen-io-front-end-2026-12-11) · [Ordered tasks and bank digests](pbe-manifest.json) · [Results](pbe-summary.json) · [Task pairs](pbe-pairs.jsonl)

## Historical comparison, 2026-10-24

The original weights and all-splits index were deleted on 2026-10-31. The utility comparison above uses the later [corrected retraining](https://github.com/abhishekraok/wandering-light/blob/3dcba313dad6d2b24d11bd1c85ae52bc8232ad8c/reports/program-embeddings-20261024/README.md). Its all-splits reference index contains held-out answers and was excluded from the utility comparison.

![Held-out retrieval and executable I/O selection](metrics.png)

| Held-out test | Trained | Random | Lexical |
|---|---:|---:|---:|
| Alternate-text recall@1 / @10, 65 behaviors | **41.3% / 72.3%** | 22.3% / 45.9% | 17.9% / 41.0% |
| I/O hidden success, grouped holdout | **12/128** | 0/128 | — |
| I/O hidden success, all official v4 | **10/45** | 0/45 | — |
| I/O hidden success, eval-linked holdout | 0/4 | 0/4 | — |

Alternate-text ranking improves over both controls; I/O retrieval remains limited. Program metrics weight behaviors equally. I/O grades the first shown-passing top-10 candidate on hidden examples; no unknown outcomes. Tiny official/eval-linked alternate-text strata (3/2 behaviors) stay separate in [metrics.json](metrics.json).

On 47 behaviors with two independently authored implementations, top-10 recall is **66.0%**, versus 39.4% random and 35.1% lexical (descriptive subset). Staged queries reach 88.9% versus 66.7% random on 18 queries: useful tolerance to staging, with misses remaining.

**Keep/discard check (2026-10-28).** Fixed TF-IDF character 3–5-grams and token 1–3-grams reach only 34.1% / 34.4% top-10 recall (independently authored subset: 29.8% / 27.7%). The learned ranking gain survives these syntax baselines. These are exploratory checks after opening the test, with no parameter sweep; one training seed. [Exact results/provenance](syntax-baselines.json), [figure](syntax-baselines.png).

This historical check supports program ranking. Distances alone do not establish equivalence.

Reproduce the added check (no stack execution):

```bash
uv run python reports/program-embeddings-20261024/check_syntax_baselines.py --run-dir /home/abhishekrao/repos/wandering-light/checkpoints/semantic-embeddings-20261024/aligned-s0 --out-dir /home/abhishekrao/repos/wandering-light/checkpoints/semantic-embeddings-20261024/utility-20261028
```

Programs in the repo's `mark-28` stack language and I/O examples map to 128-dimensional unit vectors: **387,344 parameters**, **1.5 MB** of weights; **12,837 programs**, **14.4 MiB** index. Warm CPU I/O queries: median **5.09 ms**, p95 **8.91 ms** (45 queries, four threads; encoder/scan/top-k, excluding startup/verification). Encoding performs no execution.

```python
import torch
from wandering_light.program_embedding import ProgramEmbedding, ProgramIndex

run = "checkpoints/semantic-embeddings-20261031-corrected/aligned-s0"
model = ProgramEmbedding.load(f"{run}/best.pt")
with torch.inference_mode():
    # fold accumulates add over the input list: its sum.
    programs = model.encode_programs(["0 [ add ] fold", "0 [ swap add ] fold"])
    similarity = (programs[0] @ programs[1]).item()
    examples = model.encode_io([[("[ (2 3) ]", "[ 5 ]")]])
index = ProgramIndex(model).fit(["0 [ add ] fold", "nil [ cons ] fold"])
ids, scores = index.search_io([("[ (2 3) ]", "[ 5 ]")], k=10)
neighbors = [index.programs[i] for i in ids.tolist()]
# Or precompute your own bank once:
small = ProgramIndex(model).fit(["0 [ swap add ] fold", "nil [ cons ] fold"])
ids, scores = small.search_program("0 [ add ] fold", k=2)
```

Programs use `mark-28`, the 28-operation basis. Outer brackets delimit a stack; `(2 3)` is one list value. Example order is invariant.

**Protocol.** One-layer bidirectional GRUs, hidden 128/token 48; AdamW, batch 64, temperature 0.07, weight decay 0.01, gradient cap 1, seed 0. Joint: 1,500 steps, rate 0.001, half-batch alternate-text sampling, equal I/O↔program/program↔program losses. Program-only: 500 steps, rate 0.0002, alternate-text sampling only. Frozen-program alignment: 500 steps, rate 0.001, I/O↔program only, half-batch alternate-text sampling. Validation selected **aligned step 500** before test. Five visible/16 hidden examples maximum. Configuration/W&B lineage: `provenance.json`.

**Objective correction (2026-10-30).** The published `aligned-s0` checkpoint used record-ID positives, which can make a valid program from another record a negative. Current training executes each in-batch candidate on the shown I/O subset: all matches are positives, any completed failure is negative, and incomplete outcomes leave both loss targets and denominators. A bounded per-example cache avoids repeated execution. Checkpoint selection uses the lower bound of shown-example reciprocal rank within the top ten; hidden outputs are excluded. The optional I/O-view auxiliary now pulls known matching views together without cross-record negatives. New artifacts record the objective actually used; legacy checkpoints remain loadable with unknown objective metadata. The old weights have since been deleted; historical measurements above remain unchanged.

**Data/caveats.** 9,702 fit / 1,224 validation / 1,290 test behaviors; five insufficient train records omitted. Exact programs merge with aliases; shared templates/alternative skeletons stay in one split. All 45 official v4 behaviors remain held out. Hidden inputs never enter visible views. Contrived/precondition-flagged rewrites are excluded. All 1,101 retained alternate programs pass every stored merged-domain example. Excluded bad Opus `mbpp-876` SHA-256: `0f80c1f45e2d148534defa33e2b6efce5fddaa9dc2bf6837ce97e62fad537a43`.

Peer snapshots are immutable under `/home/abhishekrao/repos/wandering-light/checkpoints/semantic-embeddings-20261024/data/{validated-v2,author-validation-v2}.jsonl`; canonical v4 and reviewed witness sources/digests are recorded in provenance. This is one seed. Equivalence is finite-domain evidence. **Held-out answers are present in the bank**: ranking success does not establish synthesis or coverage by a training-only library.

Related [staged-witness-reauthoring (#155)](https://github.com/abhishekraok/wandering-light/issues/155) found a retrieval gain; its [corrected fixed-reference comparison](../../docs/STATUS.md#superseded) leaves assembled behavior counts level.

```bash
uv run python reports/program-embeddings-20261024/plot_results.py --run-dir /home/abhishekrao/repos/wandering-light/checkpoints/semantic-embeddings-20261024/aligned-s0
uv run pytest tests/test_program_embedding{,_data,_train,_artifacts}.py -q
```

Evaluation is reusable through `wandering_light.program_embedding_eval.evaluate`;
the existing `program_embedding_train.evaluate`, `retrieval_metrics` and
`lexical_vectors` imports remain available. Ranking, tie order, seeded query
sampling, complete banks and execution grading are unchanged. `evaluate` adds
`evaluation_config` with the effective options, including defaults.

New `evaluation.json`, `untrained.json`, `initial.json` and `validation.json`
reports embed `provenance`: evaluator commit/dirty flag, actual model config,
arguments, data manifest/digests, seed, W&B URL, and `evaluation_source`.
`checkpoint_path`/`checkpoint_digest` identify the evaluated checkpoint, with
its complete training lineage in `checkpoint_metadata`; random initialization
records null checkpoint fields. Parent `initial_checkpoint_*` fields are retained
when evaluating a newly trained best checkpoint. Each report snapshots this
metadata independently of `provenance.json` and records effective evaluation
settings separately from training arguments.

New `history.json` files use a version-1 envelope with `history` (the unchanged
step/loss/validation entries) and a detached training-run `provenance` snapshot.
`program_embedding_artifacts.load_training_history(path)` returns
`(entries, provenance)` for new files and `(entries, None)` for legacy bare lists,
including empty histories. Historical history files are not rewritten.

Existing weights-only model (v2) and persistent index (v1) formats are unchanged.
Historical evaluations, published metrics and figures are preserved. Plotting
accepts older reports without embedded provenance and records their evaluation
source as unknown with a caveat; it does not infer evaluator provenance from the
library's training commit. Missing metadata never prevents loading or evaluation.
