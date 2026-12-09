# Qwen 4 35B-A3B on the fixed v4 sample

| Solver | Held-out solved | Estimated seconds per task | Estimated cost per task |
|---|---:|---:|---:|
| Qwen 4 35B-A3B IQ4_XS, high | **7/40 (17.5%)** | 180.64 | $0.02007 |
| Qwen3 30B-A3B, thinking | 6/40 (15.0%) | 84.53 | $0.00939 |
| GPT-OSS 20B, high | 9/40 (22.5%) | 221.83 | $0.0246 |

Qwen 4 gained four tasks and lost three against Qwen3. Against GPT-OSS it gained two and lost four. Its `aligned_matches` answer was the known head-of-first-list shortcut. Keeping that solve matches the figure's scoring convention. Excluding it leaves **6/40 (15.0%)**, with a longest solved witness of 25 ops (`prefix_sums`). All 40 verdicts and both historical comparisons were checked by replay. [Qwen3 and shortcut baseline](../stack-pbe-v4-baseline-20260901/README.md) · [GPT-OSS baseline](../stack-pbe-v4-local-arm-20260902/README.md)

The model completed 38 requests, of which 17 stopped at the 32,768-token limit. Two reached the 300-second deadline. One more candidate matched the shown examples and missed the held-out examples. Median decode speed across completed requests was 117 tokens/s, including reasoning. The chart prices about **7,226 seconds** at $0.40 per RTX 4090-hour. That sums 6,625.53 seconds from Ollama’s 38 completed calls, including model load, plus 300 seconds for each timeout. The harness reported 7,038 seconds from the WSL realtime clock, about 3% below the sum from Ollama’s request timers. This estimate excludes client and grading overhead. The earlier points use their published wall times. There were no API charges. [Benchmark log](benchmark.log) · [Cost and accuracy figure](../stack-pbe-v4-effort-sweep-20260927/accuracy_vs_cost.png)

The pinned seed-17 sample matched the figure's saved 40 tasks. The existing prompt shows only the input/output examples, with one untooled candidate and eight held-out examples per task. The earlier Qwen3 run used the same 32K context. The GPT-OSS point used 131K and the same request deadline. This run used the default high effort for Qwen 4 and one quantization. [Registered comparison](../../hypotheses/local-stack-pbe-models.md#qwen-4-35b-a3b-on-v4-registered-december-8-2026)

Ollama 0.40.21 served Abacus AI's `IQ4_XS` GGUF at manifest digest `fc4dc16510f4`. Ollama placed all 41 layers on the RTX 4090. Its status reported 19 GB and 100% GPU at the benchmark context, with the n-gram table memory-mapped on the host. The 31.9 GB on disk includes the n-gram embedding table alongside the 35B model. A synthetic smoke test compiled the initial CUDA kernels before the timed run, then unloaded the model. [Serving placement](ollama-ps-final.txt) · [Server timing and offload log](ollama-benchmark-timing.log) · [Quantization measurements](https://huggingface.co/abacusai/Qwen4-35B-A3B-GGUF)

Run from the `wandering-light` worktree root with the v4 corpus available. The output directory is in the main checkout. The measured Ollama digest starts with `fc4dc16510f4`. Record the digest shown by `ollama list` if the tag has moved.

```sh
uv sync --extra dev --extra experiments
ollama pull hf.co/abacusai/Qwen4-35B-A3B-GGUF:IQ4_XS
main_checkout="$(git worktree list --porcelain | sed -n '1s/^worktree //p')"
qwen_output="$main_checkout/checkpoints/qwen4-sample40-repro"
mkdir -p "$qwen_output"
OLLAMA_BASE_URL=http://127.0.0.1:11434 \
  systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
  .venv/bin/python experiments/stack_pbe_baseline.py \
  --backend llm --provider ollama \
  --model hf.co/abacusai/Qwen4-35B-A3B-GGUF:IQ4_XS \
  --effort high --ollama-think --ollama-num-ctx 32768 --ollama-timeout 300 \
  --corpus wandering_light/evals/data/stack_pbe_v4 \
  --tasks 40 --split eval --seed 17 --samples 1 \
  --out "$qwen_output/qwen4_high_v4_sample40.json"
ollama stop hf.co/abacusai/Qwen4-35B-A3B-GGUF:IQ4_XS
```

[Saved candidates and per-call metadata](qwen4_high_v4_sample40.json) · [Provenance](provenance.json) · [Working-tree patch at launch (gzip)](run.patch.gz)
