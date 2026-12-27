# Wandering Light

[![Python Package](https://github.com/abhishekraok/wandering-light/actions/workflows/python-package.yml/badge.svg)](https://github.com/abhishekraok/wandering-light/actions/workflows/python-package.yml)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
![Python Version](https://img.shields.io/badge/python-3.12+-blue.svg)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

Programming by example (PBE) as a training ground for solvers that learn from
the outcome of their own actions.

**The question:** can a small model that learns from the results of its own
search solve PBE tasks more cheaply than blind search or a frontier LLM?

## What it is

- **Tasks.** A task is a few input/output pairs. A solution is a program over a
  fixed set of pure functions that maps every input to its output. There are
  two languages: `wl-core-v1`, 118 single-argument functions over typed lists,
  and a guarded stack machine with quotations and combinators, whose default
  basis `mark-28` has 28 ops.
- **Every task is generated with a solution that runs.** `deep-corpus-v1`
  holds 31,350 typed-list tasks with a shortest distance of 1–8, certified by
  exhaustive search. `stack_pbe_v4` holds 8,800 stack tasks over 220 authored
  behaviours, each checked against an independent Python reference. The
  corpora are public on the Hugging Face Hub
  ([`stack-pbe-v4`](https://huggingface.co/datasets/abhishekraok/wandering-light-stack-pbe-v4),
  [`deep-corpus-v1`](https://huggingface.co/datasets/abhishekraok/wandering-light-deep-corpus-v1)),
  with their manifests in git.
- **Grading uses examples the solver never saw.** A stack task shows 3–6 pairs
  and holds out 8. Train and eval share no behaviour and no program shape.
- **One measure for every solver.** Breadth-first search, LLMs (hosted and
  local) and learned next-op policies of 90K–10M parameters that steer a beam
  search over executed states are compared on tasks solved and total compute,
  failed attempts included ([cost to clear](docs/metrics.md)).
- **Tools.** Four pages open in a browser, with nothing to install:
  - [The Guarded Stack](https://abhishekraok.github.io/wandering-light/stack-machine/): run a stack program one op at a
    time and see which ops the machine allows next (it shows the 52-op basis;
    the corpora use the 28-op one).
  - [`stack_pbe_v4` corpus overview](https://abhishekraok.github.io/wandering-light/): what the 8,800 tasks contain, with a
    filterable table of the 220 behaviours.
  - [Luna and Astra Part Ways](https://abhishekraok.github.io/wandering-light/run-comparison/): two frontier models on the
    same 40 tasks, stepped op by op through five where their verdicts differ.
  - [What the Basis Reaches](https://abhishekraok.github.io/wandering-light/basis/): the first, 18-op stack basis measured
    against the typed-list functions.

  Two explainers are hosted on claude.ai:
  [Where Routes Meet](https://claude.ai/artifact/X6jnExYmg6oP4fKuM6EtF2) (a
  value estimate can only be shared through a state that two programs reach)
  and
  [Written Whole, or Worked in Stages](https://claude.ai/artifact/U24qR8VcCyE2cAvikWkdUK)
  (two programs for one behaviour, replayed side by side). A graph-first corpus
  explorer, two debuggers that replay the search one expansion at a time, and a
  results dashboard run locally ([guide](docs/GUIDE.md#evaluation)).

## What it found

**Search can teach itself operations that pay for their training.**
On [traced dev](hypotheses/traced-counterexample-teacher.md#training-and-one-dev-pass),
a solver that learns reusable functions reaches **69.00%** against
**66.50%** for the earlier learner with the same search engine.
Including training and one dev pass, it uses 2.63% less CPU and
2.34% less elapsed time. A [list operation used inside an integer
program](reports/traced-open-search-20261220/access.png) illustrates
what the new actions buy.

When training must pay for itself on a short workload,
[a single practice pass](hypotheses/traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
leaves more time for new problems. At a smaller budget this
raises solves from **65.00% to 67.50%** while saving 5.40%
CPU and 21.71% elapsed time. The solver attempts more answers
and also makes more mistakes. With a longer search, the
corrected learner remains the best measured at **69.50%**.
[Waiting until a result is needed](hypotheses/traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost)
saves 18.17% CPU and 15.41% elapsed on the single-pass
job, preserving every answer.

A solver can also learn from [visible examples
alone](hypotheses/traced-refining-examples.md#cheaper-backward-requests-also-transfer-to-dev).
On traced dev it reaches **64.94%** against **63.06%**
for learning search priorities alone. Both solvers
also discover how to work backward from a goal.
In one new problem it combined a learned way to
subtract a list minimum with a learned way to square
a number. A [replay check](hypotheses/traced-practice-horizon.md#the-longer-search-gains-beyond-direct-reuse-on-dev)
places 1.44 points of the 1.89-point gain beyond
applying a single learned function or replaying
any practice program unchanged.

A separate [online version](hypotheses/streaming-function-discovery.md)
learns which operations to try and which combinations to make callable
from its own first answers. It needs neither grades nor stored solutions.
On first encounters in a training stream it reaches **71.20%** against
**69.80%** for the fixed solver with twice the attempt allowance, at
11.39% less CPU. The [same price update](hypotheses/search-learning-across-machines.md)
also improves typed function search when trained there from scratch.

![Solve-rate and cost changes across search engines](reports/traced-open-search-20261220/transfer.png)

### Earlier benchmarks

![Accuracy against cost on the stack_pbe_v4 40-task sample](reports/stack-pbe-v4-effort-sweep-20260927/accuracy_vs_cost.png)

*Tasks solved of 40 against dollars per task. The best 1M-parameter policy (top
star) solves 14 at about $0.0001. The best frontier LLMs solve 24–27 at
$0.005–0.03. Blind search solves 6. The policy was trained on this task family;
the LLMs saw the language for the first time
([details](reports/stack-pbe-v4-effort-sweep-20260927/README.md)).*

1. **Held-out grading changes the LLM result.** The best frontier model fits
   the shown examples on 94.9% of 1,800 tasks but solves 55.3%. On the other
   714 its program fails the held-out examples. That happens on 52.6% of tasks
   with 3 shown pairs and 29.6% with 6
   ([codex-exec-frontier-effort-curve (#123)](https://github.com/abhishekraok/wandering-light/issues/123)).
2. **A small policy needs a tenth of the executions blind search does.** On
   typed lists a 90K-parameter policy solves 12 of 48 tasks at distance 5–8.
   Search on the same budget solves 1
   ([report](reports/materialized-rollout-20260829/README.md)).
3. **Long programs are the wall.** On 44 tasks converted from MBPP, CodeARC and
   LeetCode (median solution 150 ops) the system solves 1, and searching 8x
   deeper solves no more. Even for policies trained on that task family, the
   correct steps trail the top choices by 107–125 nats over a solution (the
   shortfall). A beam of width 64 absorbs about 4.2
   ([clear-world-v3 (#161)](https://github.com/abhishekraok/wandering-light/issues/161)).
4. **Shortening programs still leaves a hard choice for the beam.** 65 recurring loop patterns
   cover 59.8% of training ops and shorten held-out programs 1.72x, yet cut the
   shortfall only 1.01–1.02x: 61–67% of it sits in the glue between patterns
   ([mine-v4-library (#148)](https://github.com/abhishekraok/wandering-light/issues/148)).
   Offering 133 macros as actions makes the long tasks 5x shorter and lifts
   solves from 0–1 to 3–4 of 44, but a macro costs 4.0–4.25 nats to pick
   against 1.65–1.75 for a base op
   ([macro-action-space (#162)](https://github.com/abhishekraok/wandering-light/issues/162)).
5. **A learned task proposer was not worth keeping.** 91 of 98 of its length-5
   tasks had a shorter solution. Enumeration with certified distances replaced
   it
   ([drop-the-proposer (#27)](https://github.com/abhishekraok/wandering-light/issues/27)).
6. **Validation loss picks the wrong checkpoint.** Selecting on it gives 52.3
   verified solves of 300; the best fixed epoch gives 85.3
   ([epoch-selection-in-behaviours (#154)](https://github.com/abhishekraok/wandering-light/issues/154)).

These numbers are as of 2026-12-06. Browse the [experiment records](hypotheses/) for what was tried, what worked and the supporting evidence. The [project status](docs/STATUS.md) lists current claims and corrections. The [historical tables](docs/RESULTS_DETAILED.md) include the earlier induction and proposer runs.

Per-model sweeps behind the figure:
[Sonnet 5.5](reports/stack-pbe-v4-sonnet55-20260928/README.md),
[GPT-6.1 Sol](reports/stack-pbe-v4-sol61-20260929/README.md),
[Haiku 5.5](reports/stack-pbe-v4-haiku55-20261011/README.md),
[GPT-6.1 Terra](reports/stack-pbe-v4-terra61-20261027/README.md),
[Fable 5.2](reports/stack-pbe-v4-fable52-20261110/README.md),
[GPT-6.2 Sol](reports/stack-pbe-v4-sol62-20261117/README.md) and
[GPT-6.2 Astra](reports/stack-pbe-v4-astra62-20261117/README.md). Training
curves for the earlier line are in
[WandB](https://wandb.ai/abhishekraok-na/wandering-light-rl_proposer/reports/Initial-Wandering-Light-project-report--VmlldzoxNjExOTQ3Mg?accessToken=21hou3g702spnui44p3bn1arsplg4t0m0yvbcrchn9hfe8b6gdzn8ncq8wpe5721).

## Open questions

- When does a library make search cheaper, and not only programs shorter?
- How should a solver choose its next sub-goal, the glue where most of the cost
  sits?
- Does growing a library beat context memory or weight updates for continual
  learning, at equal compute? Not measured here yet.

## Closest prior work

[CrossBeam](https://arxiv.org/abs/2203.10452),
[LambdaBeam](https://arxiv.org/abs/2306.02049) and
[ExeDec](https://arxiv.org/abs/2307.13883) (learned policies over executed
states); [DreamCoder](https://arxiv.org/abs/2006.08381) and
[Stitch](https://arxiv.org/abs/2211.16605) (library learning);
[Is Programming by Example solved by LLMs?](https://arxiv.org/abs/2406.08316);
[Absolute Zero](https://arxiv.org/abs/2505.03335) (self-proposed tasks).

## Motivation
Currently LLMs are trained to imitate text on the internet.
As a result they do not know what they know and do not know, which causes hallucination.
They lack a world model (See Sutton's [age of experience](https://storage.googleapis.com/deepmind-media/Era-of-Experience%20/The%20Era%20of%20Experience%20Paper.pdf)).
Instead of next token prediction we would like a training approach that lets models take action and learn from its outcome.
We call this self supervised tool-use learning (SSTL).
We can consider function calling or tool use as taking an action.
We also want a task that is infinitely scalable for learning, bound only by computation.
Programming by Example (PBE) provides such an environment, where the model is tasked to find a series of functions that transforms a given inputs to outputs.

We would like to develop some **meta cognition capabilities** in the model.
Given any task the model should be able to classify it into one of these 3 possibilities.

  1. Confidently say it can solve this
  2. Confidently say it cannot solve this
  3. Unsure

This lets it keep learning boundlessly in the future by exploring the unsure tasks.
A value function in the RL paradigm should help with this.

### The tasks
On the typed-list substrate each state is a list of values (e.g. the integers `[1,2,3]`).
Using the naming convention of [Absolute Zero Reasoner](https://github.com/LeapLabTHU/Absolute-Zero-Reasoner):

```mermaid
flowchart LR
    A["[1, 2, 3]"] -->|inc| B["[2, 3, 4]"]
    A -->|double| C["[2, 4, 6]"]
    A -->|neg| D["[-1, -2, -3]"]
    C -->|inc| E["[3, 5, 7]"]
    B -->|double| I["[4,6,8]"]
    A -->|int_to_str| F["['1', '2', '3']"]
    F -->|repeat| G["['11', '22', '33']"]
    D -->|neg| A
    E -->|neg| H["[-3, -5, -7]"]
```

**Induction.** Train a solver that finds the shortest path between two states
(`[1,2,3] -> [3,5,7]`), a path being a sequence of pure functions such as
`double, inc`. The typed-list functions take one argument and return one value;
the stack machine is the multi-argument substrate, where a program is a
sequence of ops over a stack and a task is several input/output pairs one
program must satisfy at once.

**Propose.** The learned proposer was retired ([why](https://github.com/abhishekraok/wandering-light/issues/27)): tasks
now come from generators, a certified-shortest sweep on the typed-list
side and a hand-written behaviour catalogue on the stack machine, so each task
carries a certified distance or an authored witness rather than an estimate.

## Run it

[`docs/GUIDE.md`](docs/GUIDE.md) has installation, tests, the project layout,
usage, evaluation and training. Everything runs on a single machine; a GPU is
optional.

The code is Apache-2.0. Tasks adapted from MBPP, CodeARC, LeetCodeDataset,
BIG-bench and DreamCoder, and LambdaBeam's handwritten tasks, keep their own
licences ([credits](docs/GUIDE.md#data-sources-and-credits)).
