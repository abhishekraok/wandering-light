# Qwen 4 IQ4_XS effort sweep on the fixed v4 sample

| Effort | Context | Held-out solved | After known shortcut | Timeouts | Benchmark-clock $/task | Host-time $/task |
|---|---:|---:|---:|---:|---:|---:|
| [`off`](off_65536.json) | 64K | 0/40 (0.0%) | 0/40 (0.0%) | 2 | $0.00181 | $0.00201 |
| [`low`](low_65536.json) | 64K | 6/40 (15.0%) | 6/40 (15.0%) | 16 | $0.01845 | $0.02042 |
| [`high`](high_65536.json) | 64K | 8/40 (20.0%) | 7/40 (17.5%) | 13 | $0.01845 | $0.02009 |
| [`xhigh`](xhigh_65536.json) | 64K | 10/40 (25.0%) | 9/40 (22.5%) | 18 | $0.02157 | $0.02194 |

**Xhigh led at 10/40 (25.0%)**. It solved all eight tasks that high solved and added `min_pair` and `drop_last`. The estimated cost premium is 17% on the benchmark clock and about 9% by host timestamps. The 64K high arm scored 8/40 versus the earlier 7/40 at 32K. Of the 17 earlier context stops, one became a solve (`keep_below`), seven returned programs that failed held-out grading, and nine hit the deadline. High gained four tasks and lost three in this paired comparison. The two contexts use separate stochastic draws. [Earlier 32K result](../stack-pbe-v4-qwen4-20261208/README.md)

The first `off` attempt reached 32K on task 20. It was saved and restarted from task one at 64K. The larger context carried forward into low, high and xhigh. Each completed arm used the identical seed-17 sample, prompt, parser and one answer per task. The 300-second request deadline stayed fixed. No scored arm reached the 64K context limit. The figure retains the known `aligned_matches` shortcut. On the counterexample `[ (1 2 3) (9 2 3) ]`, the reference returns `(2 3)`. The high and xhigh programs return `(1)` and `(9)`, respectively. [Registered protocol](../../hypotheses/local-stack-pbe-models.md) · [32K off attempt](off_32768.json)

Ollama served the Abacus AI `IQ4_XS` weights on one RTX 4090. The imported template rejected `xhigh`, so the final arm used a local alias with Ollama's Qwen 4 renderer and parser. The alias reused the same weights, projector and stop parameters. Its synthetic prompts for off, low and high matched the embedded template exactly, the xhigh prompt identified the requested level, and sampler logs agreed across the three thinking arms. [Serving evidence](serving-proof.json)

Both estimates apply $0.40 per 4090-hour. The plot uses active harness time for the four new points and Ollama request timers for the earlier 32K high point. The host estimate uses WSL realtime timestamps around each run. WSL realtime advanced 33.79 seconds during a probe where Windows advanced 33.57 seconds and the harness clock advanced 30.25 seconds. Low paused after 33 graded tasks for Chrome playback. We joined that prefix to the final seven and replayed the merged result. Both cost estimates exclude the pause and interrupted call and include the reload. [Provenance](provenance.json) · [Saved low prefix](low_65536_pre_pause.json) · [Saved continuation](low_65536_resume_33.json) · [Updated figure](../stack-pbe-v4-effort-sweep-20260927/accuracy_vs_cost.png)
