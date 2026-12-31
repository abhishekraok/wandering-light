# Running Wandering Light

Installation, tests, the project layout, usage, evaluation and training. The
[README](../README.md) says what the project is and what it found.

## Installation
Python 3.12 or later (CI pins 3.12.8). We use [uv](https://docs.astral.sh/uv/);
the committed `uv.lock` pins every transitive dependency, and `torch` comes from
the CUDA 12.8 index, which also runs on CPU.

```bash
git clone https://github.com/abhishekraok/wandering-light.git
cd wandering-light
uv sync --extra dev --extra experiments   # what CI installs; both extras are needed for the tests
```

Then either activate the venv (`source .venv/bin/activate`) or prefix commands with `uv run`.
The two browser tests need `uv run playwright install chromium` once and skip themselves without it.

Corpus payloads are public datasets on the Hub, fetched and digest-checked from their tracked manifest:

```bash
uv run python -c "from wandering_light.corpus_hub import fetch_corpus; fetch_corpus('wandering_light/evals/data/stack_pbe_v4/manifest.json')"
```

<details>
<summary>Don't have uv? Fallback with pip</summary>

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,experiments]"
```
Note: pip won't respect `uv.lock`, so transitive versions may drift.
</details>

## Testing

```bash
uv run pytest              # offline; excludes the tests marked `network`
uv run pytest -m network   # downloads corpora and policy checkpoints from the Hub; no token needed
uv run ./lint.sh ci        # what CI runs: ruff check + ruff format --check
uv run pytest -m hypothesis --hypothesis-profile thorough   # only the property tests, on 2,000 generated examples each, not 100
```

Run the linter through `uv run` so the pinned ruff is used rather than one on `PATH`.

A property test (marked `@given`) checks a claim on inputs that
[Hypothesis](https://hypothesis.readthedocs.io) generates. When one fails it
prints the smallest failing input it could find and saves it under
`.hypothesis/` (git-ignored), so the next local run tries that input first.
Locally the inputs differ from run to run; on CI they are the same every time.

## Project Structure

```
.
├── wandering_light/
│   ├── typed_list.py, function_def.py, executor.py, trajectory.py   # typed-list substrate
│   ├── common_functions.py          # the 118 wl-core-v1 functions
│   ├── basis_set.py, basis_sets/    # versioned, content-addressed basis manifests
│   ├── stack_machine.py             # the guarded concatenative machine and its three bases
│   ├── stack_pbe.py                 # behaviour catalogue and behaviour-first task generation
│   ├── stack_pbe_eval.py            # held-out grading of candidate programs
│   ├── quotation_guard.py           # search-level pruning of open-quotation states
│   ├── solver.py                    # random, BFS, LLM and rollout (beam) solvers
│   ├── rollout_policy.py, stack_policy.py, stack_beam.py   # learned next-op policies, beam search
│   ├── compute_optimal.py           # cost-to-clear metrics, certified optimal-action sets
│   ├── corpus_hub.py, policy_hub.py # Hub fetch/publish for corpora and policy checkpoints
│   ├── shortest_path_data.py, stack_machine_corpus.py   # certified-shortest corpus generation
│   ├── proposer_pilot/graph.py      # TrajectoryGraph, the persistent state graph
│   ├── rollout_debugger/            # interactive rollout debugger (see its README)
│   ├── stack_debugger/              # the same for the mark-28 beam on stack_pbe_v4
│   ├── evals/                       # run_evaluation, trajectory_graph_app, dashboard, explorer, data manifests
│   └── training/                    # sft.py, rl_grpo.py, deep-corpus tokenizer and data
├── hypotheses/                      # research questions, attempts and outcomes
├── experiments/                     # the scripts behind the measurements
├── reports/                         # one directory per measured run
├── docs/                            # STATUS, RESULTS, RESULTS_DETAILED, metrics, stack_machine_explorer.html
├── web/trajectory-graph/            # Vite/TypeScript client for the graph explorer
├── web/stack-workshop/              # Vite/TypeScript client for Signal House (see its README)
└── tests/
```

## Usage

### Run the current best system on a task file
```bash
uv run python -m wandering_light.solve tasks.jsonl.gz
```
`tasks.jsonl.gz` holds one `stack_pbe` task per line (`.jsonl` or `.jsonl.gz`,
the format `python -m wandering_light.stack_pbe` writes; a corpus directory
also works). Every task is attempted in file order and graded on its held-out
examples; the output is one line per task with the verdict and the wall-clock
charged, then the pair `docs/metrics.md` defines: coverage and total wall-clock
over every task attempted, solved or not. Programs solved earlier in the run
are replayed before each search, inside the clock. What "the best system" is
lives in one record, `BEST` in `wandering_light/solve.py`: a checkpoint pinned
to a Hub revision (fetched once, into `~/.cache/wandering-light/`; the repo is
public, so no token is needed) and the search it runs under. It changes
only with a cohort measurement on
[best-system-command (#158)](https://github.com/abhishekraok/wandering-light/issues/158).

### Solve traced tasks with learned stack fragment costs

Use the [fragment experiment](../hypotheses/traced-fragment-search.md)
for `stack_pbe_traced_v1`. It needs a C++20 compiler and the private
train and dev payloads. The commands below run from the repo root on
UltraDesk. They keep outputs in the main checkout. The policy is a 262 KiB
file of word costs, feature weights and training metadata. The first
block runs the saved policy with 20 ms per task.

```bash
uv sync --extra dev --extra experiments
main="$HOME/repos/wandering-light"
data="$main/checkpoints/traced-values-20261207/payloads-test-carve"
train="$data/stack_pbe_traced_v1_train.jsonl.gz"
dev="$data/stack_pbe_traced_v1_dev.jsonl.gz"
policy="$main/checkpoints/traced-replay-20261220/clean-p2.npz"
out=$(mktemp -d "$main/checkpoints/fragments.XXXXXXXX")
fragment_run() {
  systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
    taskset -c 0-7 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python -m "experiments.traced_fragments.$1" "${@:2}"
}
fragment_run run "$dev" "$out/learned.json" --slice all --attempts 50000 \
  --solve-ms 20 --timed-joins --lift --joins .1 --model "$policy"
```

The summary has per-band solves and terminations. The neighboring
`.rows.jsonl` file includes expanded mark-28 programs, attempts, VM
executions, solve times and grades. The 20 ms cap includes policy
inference and program expansion. A solution returned late does not
count. Both policies reserve 10% of remaining clock and attempts for
combining known fragments. One attempt tries one word across shown
examples or one final join probe. The grader gets the hidden examples
only after selection. A missing grade stays unscored.

Use a fresh process and output name per run. For each fixed control
omit `--model "$policy"` and change the output name. To try other
budgets, replace `--attempts 50000 --solve-ms 20 --timed-joins` in
the first block with one of the options below, keeping `--lift --joins .1`.

| Options | What changes |
|---|---|
| `--attempts 1000000 --solve-ms 100 --timed-joins` | Deadline curve. Substitute 5, 20, 100, 500 or 1500 ms. |
| `--attempts 10000` | Reproducible short search without a clock. Try 15k fixed for the larger control. |
| `--attempts 50000` | Primary equal-work comparison. |
| `--attempts 100000 --indexed` | Reserve half the attempts on list outputs to infer a filter or an indexed map. |
| `--attempts 100000 --indexed --indexed-reserve 10` | Allocate 90% to ordinary search and 10% to the [second question](../hypotheses/traced-solving-inferred-questions.md#a-small-reserve-pays-on-excluded-sources). |
| `--attempts 100000 --indexed --indexed-reserve 10 --affine` | After both searches miss, try a [formula over existing results](../hypotheses/traced-finding-an-output-transformation.md#the-formula-adds-half-a-point-on-reused-traced-dev-with-an-uncertain-gain). |
| `--attempts 1000000 --indexed` | Same decomposition with more search. |
| `--attempts 1000000 --solve-ms 1500 --timed-joins --indexed` | Share the deadline with the list subproblems. |

With `--indexed`, tasks with list answers reserve half the attempts
by default for a second search if the first fails. Set
`--indexed-reserve` to a whole percentage from 1 to 99 to change
the share. The reserve rounds up, leaving at least one direct
attempt. With a clock, the first search always gets half the time
left after pricing, independent of the attempt split. The second uses
the remaining time to infer a filter or a length and indexed item.
It must assemble a single mark-28 program and replay it on all shown
inputs before returning. The outer clock includes this work. Other
tasks use the full budget for direct search.

For **independent requests**, `--affine` lets a failed direct search
propose a change of units or a linear combination of two completed
expressions. If indexed search is enabled, its answer has priority.
The solver checks the resulting program on the shown examples before
submission. The `affine` field on a returned row identifies a constant,
single expression or pair. The fit and its replay use time outside the
enumeration counter. Include them when comparing costs. Use first-fit
evaluation with an attempt limit and no trace.

For a **batch** with repeated ordered inputs, add `--share-answers`
to a first-fit evaluation with an attempt limit, for example
`--attempts 100000 --indexed --indexed-reserve 10 --share-answers`.
The solver may use the other visible questions in the same job.
It tries one operation on independently submitted answers found
in fewer attempts. It expands the donors into a standalone
program, checks the shown examples and only then sends the batch
for grading. Keep this [batch comparison](../hypotheses/traced-reusing-answers.md#earlier-answers-also-help-at-covered-cost)
separate from independent jobs. The attempt limit is for each
independent search. Add `shared_attempts` and `shared_executions`
to its counters when present. Replacements keep the original
submission under `independent`. Each `shared` operand refers to a
zero-based input from the bottom or an answer in batch order.

To rebuild the policy, run these commands with the same variables. Both
mining passes exclude the tuning groups in train. The first verified
program for a task wins. No pre-existing checkpoint is needed.

```bash
fragment_run run "$train" "$out/mine1.json" --slice mine --attempts 50000
fragment_run policy "$train" "$out/p1.npz" "$out/mine1.rows.jsonl"
fragment_run run "$train" "$out/mine2.json" --slice mine --attempts 100000 \
  --model "$out/p1.npz"
fragment_run policy "$train" "$out/p2.npz" \
  "$out/mine1.rows.jsonl" "$out/mine2.rows.jsonl"
```

For a cheaper rebuild, add `--lazy` to each mining pass and
`--skip-solved "$out/mine1.rows.jsonl"` to the second. These
changes reproduced the functions and the active price parameters
on the traced payload. Skipping work changes the optional failure
statistic. Use the original commands if you price failure risk.

For the [library experiment](../hypotheses/traced-open-search.md#learned-functions-on-traced-dev),
fit on the same verified paths with `--library-size 96`. The model stores
the functions and their prices. The runner restores them automatically.

```bash
fragment_run policy "$train" "$out/library.npz" \
  "$out/mine1.rows.jsonl" "$out/mine2.rows.jsonl" --library-size 96
fragment_run run "$dev" "$out/library.json" --slice all --attempts 50000 \
  --solve-ms 20 --timed-joins --lift --joins .1 --model "$out/library.npz"
```

Add `--lazy` to either first-fit run to screen each proposal on
the shortest shown pair. The solver stops at the first mismatch
and completes a fragment when it can feed a later expression. Only
full columns merge. Screening and completing the same proposal cost
one attempt, and the counter for VM executions includes both phases.
With `--timed-joins`, both handwritten and learned joins use only
completed fragments. Without this switch, either method can complete
pending fragments on demand within the remaining budget.
Use this mode without `--trace`, `--effect` or multiple fits.

Add `--cache-calls` to reuse the results of repeated inner calls
in map, filter and fold during each native search. This optional
[80 KiB table](../hypotheses/traced-selective-reuse.md) expires
when the search finishes. A hit still spends the original VM fuel.
The switch works during mining and with `--lazy`, including the
list subproblems. Use the same flag on both solvers to compare
learning at the same execution speed.

To reuse **code** across different arguments, add
`--compile-loops` to both `fragment_run run` commands
in the [short run](#run-the-one-pass-learner-on-training-tune).
Leave the policy and audit commands unchanged. In Python use
`Solver(words, compile_loops=True)`. It works with or without
`--cache-calls`. After a result cache miss the solver can
translate a loop body to register instructions once within
the current search. A captured argument such as the addend
in a map can change between calls. The result cache still
checks the full program and inputs.

The [translator](../experiments/traced_fragments/loops.hpp)
shares integer operations and nested control flow with
the ordinary VM. Unsupported programs, full tables and deep
calls fall back to interpretation. A translated call still
pays the original fuel. Compare at fixed attempts with enough
time to finish, since a time limit can stop a faster solver
at a different point. The [training comparison](../hypotheses/traced-specializing-execution.md#sharing-code-across-captured-values-repays-translation)
includes separate build times.

For the [single-pass comparison](../hypotheses/traced-counterexample-teacher.md#one-pass-and-a-larger-deployment-on-excluded-sources),
start with the lifted vocabulary and backward joins. Search
each mining request once. Keep verified first submissions,
then learn the functions and prices together. No earlier
checkpoint or extra examples are needed. With the variables
from this section, run from the wandering-light root.

```bash
fragment_run run "$train" "$out/once.json" --slice mine --attempts 100000 \
  --lift --joins .1 --lazy --cache-calls
fragment_run policy "$train" "$out/once.npz" "$out/once.rows.jsonl" \
  --lift --library-size 96
fragment_run run "$train" "$out/once-tune.json" --slice tune --attempts 400000 \
  --lift --joins .1 --lazy --cache-calls --model "$out/once.npz"
fragment_run audit "$train" "$out/once-check.json" \
  "$out/once.json" "$out/once-tune.json"
```

This checks the recipe on the tuning groups. The reported
comparison measures new fits on complementary groups of mining
data. Its 400k deployment limit was affordable after charging
for each learner's entire training run. The limit that fits
a given budget changes with how often the model is reused.

The [frozen dev comparison](../hypotheses/traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev)
uses this same model. With the variables above, run the
chosen limit and its first covering fixed control as follows.

```bash
fragment_run run "$dev" "$out/once-dev.json" --slice all --attempts 400000 \
  --lift --joins .1 --lazy --cache-calls --model "$out/once.npz"
fragment_run run "$dev" "$out/fixed-dev.json" --slice all --attempts 1250000 \
  --lift --joins .1 --lazy --cache-calls
fragment_run audit "$dev" "$out/dev-check.json" \
  "$out/once-dev.json" "$out/fixed-dev.json"
```

The attempts shown here fit the measured cost on the
original machine. For a fresh cost comparison include
mining and fitting in the learner's bill. Include grading
in both bills. Time the independent audit separately.

For the price control, repeat the `policy` command with
`"$out/prices.npz"` as output and omit `--library-size 96`.
Run and audit with that model at the same 400k limit.

For the [faster verified comparison](../hypotheses/traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost)
append `--refine-joins --delay-by-type` to every
`fragment_run run` command above for one pass, including
mine and both controls. Use a fresh output directory
and fit both policies from the resulting practice rows.
The first price-only limit covering both clocks was
500k. Fixed search needed 1.25M. Keep the learner
with functions at 400k.

For [selective verification](../hypotheses/traced-selective-verification.md)
add `--selective-verification` only to the offline
`--slice mine` run with one fit. This checks training
programs on the same pairs as before. It asks the ordinary
interpreter about unresolved examples when the answer can
still affect the training label. The fast interpreter
has tighter bounds and its results are provisional.
Use the ordinary `audit` command on the training rows
to check agreement. Leave deployment and its grading
unchanged.

#### Run the one-pass learner on training tune

For a short comparison, run in a `wandering-light`
worktree with the [setup and shell function](#solve-traced-tasks-with-learned-stack-fragment-costs)
above. Stop after the function definition and use
fresh paths for the commands below. They use
training data only. The learner sees solutions from
search on `mine` and no labels from `tune`.

```bash
fragment_run run "$train" "$out/practice.json" --slice mine --attempts 100000 \
  --cache-calls --lazy --joins .1 --lift --refine-joins --delay-by-type \
  --selective-verification --probe-types
fragment_run policy "$train" "$out/learner.npz" "$out/practice.rows.jsonl" \
  --optimizer pcg --library-size 96 --lift
fragment_run run "$train" "$out/tune.json" --slice tune --attempts 100000 \
  --cache-calls --lazy --joins .1 --lift --refine-joins --delay-by-type \
  --model "$out/learner.npz"
fragment_run audit "$train" "$out/check-practice.json" "$out/practice.json"
fragment_run audit "$train" "$out/check-tune.json" "$out/tune.json"
```

The first command runs the fixed solver and verifies
the programs it finds. The second extracts repeated
computations as callable functions and learns prices
for the expanded vocabulary. The third solves new
requests. Charge all three, including grading, for
a single deployment. Measure the independent audits
separately. Check for missing grades and timeouts
before comparing solves.

For the [ordinary control](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-answers-and-most-of-the-savings),
repeat with fresh paths and omit only `--probe-types`.
Return types inferred by probing can be wrong.
This command leaves [early answers](#learn-when-to-accept-an-early-answer)
off. See [future work](STATUS.md#future-work) for
the current comparisons and decisions.

#### Fit action prices with preconditioned conjugate gradients

To try the [preconditioned fit](../hypotheses/traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev)
on the same training rows, use a new model path.

```bash
fragment_run policy "$train" "$out/once-pcg.npz" "$out/once.rows.jsonl" \
  --lift --library-size 96 --optimizer pcg
```

Pass `--model "$out/once-pcg.npz"` to the deployment
command and use a separate result path. The fit uses
40 nonlinear conjugate gradient steps with NumPy
and requires positive `--reg` (default 16). Keep
the single-threaded BLAS settings in `fragment_run`.
The objective and file format match the default
`--optimizer lbfgs`. Individual rounded prices can
differ.

To try the [10% reserve](../hypotheses/traced-solving-inferred-questions.md#the-dev-gain-from-a-second-question-is-uncertain)
after this fit, run from the `wandering-light` root on training tune.

```bash
fragment_run run "$train" "$out/reserve.json" --slice tune --attempts 100000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/once-pcg.npz" --indexed --indexed-reserve 10
```

To try the optional fit, keep those settings and use a new output.

```bash
fragment_run run "$train" "$out/reserve-fit.json" --slice tune --attempts 100000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/once-pcg.npz" --indexed --indexed-reserve 10 --affine
```

#### Learn when to accept an early answer

Try the [learned stopping rule](../hypotheses/traced-pricing-answers.md#prediction-saves-time-at-200k-on-dev-and-misses-the-smaller-budget)
from the `wandering-light` root with the variables and
`fragment_run` above. Use fresh paths for each run.

```bash
fragment_run run "$train" "$out/early.json" --slice mine --attempts 100000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --probe-types --early-joins --selective-verification --verify-early
fragment_run policy "$train" "$out/early.npz" "$out/early.rows.jsonl" \
  --lift --library-size 96 --optimizer pcg --fit-stopping
fragment_run run "$train" "$out/early-tune.json" --slice tune --attempts 200000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/early.npz" --early-joins --predict-early
fragment_run run "$train" "$out/wait-tune.json" --slice tune --attempts 200000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/early.npz"
fragment_run audit "$train" "$out/early-check.json" \
  "$out/early.json" "$out/early-tune.json" "$out/wait-tune.json"
```

* `--probe-types` predicts which calls produce
  integers or lists using synthetic examples.
  A group predicted to yield the wrong kind for
  the answer pays for its attempts but waits
  until another operation can use it. A surprise
  can cost a solution. Uncertain groups run
  normally. The summary lists `predicted_kinds`
  in vocabulary order (0 unknown, 1 integer,
  2 list). To try just the type probes, remove
  both early flags in practice and omit
  `--fit-stopping`. Use the waiting deployment.
* `--verify-early` checks the first early join
  in verified practice. Search resumes on rejection
  with the same remaining allowance. The check
  and proposal appear under `checked_exit`.
  `--fit-stopping` uses these labels to fit a
  ridge regression predicting error from the
  shown question and proposed program. The price
  model and stopping coefficients share a file.
  Older price checkpoints still work for ordinary
  search.
* `--predict-early` uses a threshold fitted to
  accept the lowest-risk 70% of training proposals.
  The actual acceptance rate can differ. The row
  records the proposal, score and choice as
  `decision` when a proposal was available. No
  grading example enters that choice. The waiting
  control uses the same price model and gives up
  the early join entirely. With `--early-joins`
  alone, search accepts its first early solution.
* Use offline lazy searches with positive
  attempt-based joins for both early flags. Keep
  the probe option separate from profiling,
  masks, repairs, custom inverses or budget
  extensions. Time the whole job in fresh
  processes, including the verification and fit.

To run the [combined learner](../hypotheses/traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev)
with the model above, use this command on training
tune from the `wandering-light` root. Only the original
request uses the stopping rule. Generated questions
wait for ordinary search. Remove `--early-joins`
and `--predict-early` together to wait everywhere.

For [faster execution](../hypotheses/traced-specializing-execution.md#the-public-loop-compiler-saves-time-even-after-a-build)
add `--compile-loops` alongside `--cache-calls` in
the `early.json` practice run and in the combined
deployment below. Use the same policy command,
attempt limits and audits. The timing comparison
uses fresh processes with native builds reused.
The separate build estimate adds one compilation
of the search library per complete job.

```bash
fragment_run run "$train" "$out/combined-tune.json" --slice tune --attempts 175000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/early.npz" --early-joins --predict-early \
  --indexed --indexed-reserve 10 --affine
fragment_run audit "$train" "$out/check-combined.json" "$out/combined-tune.json"
```

To try [early completion](../hypotheses/traced-finding-an-output-transformation.md#a-formula-using-one-computed-value-passes-the-training-screen),
add `--early-completion` to the combined deployment
only. After a missed or declined early join, search
tries the list subquestion with up to 1k attempts
from its reserve, then a formula using one computed
value. Both must pass the shown examples. On a miss,
the main search resumes and any final list search
uses the remaining reserve. The final formula can
still combine two values. `early_indexed_attempts`
is included in `indexed_attempts` and total attempts.
`early_completion` names the route if it returned
early. Compare with the same command without the
option, changing the output path.

#### Let a student finish practice

Use [the short practice schedule](../hypotheses/traced-sampling-deep-practice.md#changing-teachers-saves-time-with-a-loss-on-longer-problems)
from the `wandering-light` root with `fragment_run`, `train`
and `out` set as above. Use fresh paths. This is an
experiment on training data. At the same search limit the
prototype saved time and lost some longer programs.

```bash
fragment_run run "$train" "$out/student.json" --slice mine --attempts 20000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --probe-types --selective-verification --student-attempts 10000
fragment_run policy "$train" "$out/student.npz" "$out/student.rows.jsonl" \
  --lift --library-size 96 --optimizer pcg --fit-stopping
fragment_run run "$train" "$out/student-tune.json" --slice tune --attempts 200000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/student.npz" --early-joins --predict-early \
  --indexed --indexed-reserve 10 --affine
fragment_run audit "$train" "$out/student-check.json" \
  "$out/student.json" "$out/student-tune.json"
```

* The first pass produces the labels for early stopping,
  including rejected joins. Set `--student-attempts 0`
  to stop there. Otherwise a temporary price model and
  up to 96 functions are learned from verified solutions.
  Without any such solutions the first pass stands.
* Give rejected joins and requests still blank at the
  forward limit to this student once. It starts fresh,
  without the initial type probes. Each row charges both
  searches. An incomplete grade stays unscored.
* On retried rows `prefix` records the first search,
  `student_actions` uses the temporary library in
  `handoff.extra` and `program` is the actual submission.
  The final fit uses `actions`, with temporary calls
  expanded so it can rebuild the library from scratch.
  Charge both fits in any timing comparison.

#### Estimate a change in search effort

With a correct **forward** solution, estimate how long the same computation
might take under new prices. From the `wandering-light` root, this example
lowers the cost of a word and accounts for competition from cheaper programs.

```bash
uv run python - <<'PY'
import numpy as np
from experiments.traced_fragments.volume import forecast
from experiments.traced_fragments.words import vocabulary

words = vocabulary(lift=True)
old = np.array([[w.cost for w in words]])
new = np.array([[3 if w.name == "sum" else w.cost for w in words]])
paths = [["copy-0", "sum", "inc"]]
attempts = [1000]  # illustrative previous effort
estimate = forecast(paths, attempts, [1], words, old, new)
print(f"Estimated change {np.expm1(estimate[0] - np.log(attempts[0])):+.2%}")
PY
```

Batch rows from a single pair of policies. The third argument is the
number of inputs per request. Use the solver's rounded prices in
vocabulary order, excluding input reads. If the learned libraries differ,
pass their metadata lists as `source=old_extra, target=new_extra` and
include their prices after the base words. The function rewrites
each tree using the target library and returns log attempts, floored at zero.
Use the [estimates for coarse comparisons](../hypotheses/traced-predicting-search-changes.md#reprice-the-computation-when-the-language-changes).
They cannot tell which unsolved requests will become solvable.

#### Compare solvers with a partial rerun

If you have already graded other solvers on the same requests,
[use their errors to choose what to repeat](../hypotheses/learning-which-searches-to-repeat.md).
Run from the `wandering-light` root.

```bash
uv run python - <<'PY'
import numpy as np
from experiments.search_evaluation import sample

# Toy histories with one request per row and one old solver per column.
old = np.tile([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0]], (50, 1))
work = np.tile([[1, 1, 2], [5, 4, 6], [9, 7, 7], [9, 9, 9]], (50, 1))
draw = sample(old, work, 0.20, rng=np.random.default_rng(0))

# In a live comparison, run both solvers on draw.indices in this order.
i = draw.indices
grades = np.column_stack((i % 4 < 2, (i % 4 == 0) | (i % 3 == 0)))
a, b = draw.estimate(grades)
print(f"Estimated solve rates {a:.2%} and {b:.2%}")
print(f"Estimated change {(b - a) * 100:+.2f} percentage points")
PY
```

Use binary grades and nonnegative costs such as executions.
Keep each row aligned with the same request. The sampler
predicts where solvers will disagree and pairs requests of
similar cost. Set `uniform=True` for the same ordering with
constant probabilities. The target caps expected requests
and predicted work. Actual work and runtime can exceed it.

Freeze the new policies before drawing. Give them the same
subset, with fresh evaluations for every selected request.
The [estimator](../experiments/search_evaluation.py) adds
the mean of the old predictions and a weighted correction
from observed errors. The shared prediction cancels for
a difference. The result is unbiased over draws on this
fixed set and can exceed the usual percentage range.
Clipping, stopping early or choosing a winner from these
results can introduce bias. Confirm choices separately.

#### Limit the callable library after training

To [train with all labels and call only the top half](../hypotheses/traced-training-with-extra-functions.md#half-the-calls-and-all-the-training-labels-pass-the-screen),
use the same model and set `--library-prefix 48` at deployment.

```bash
fragment_run run "$train" "$out/half-calls.json" --slice tune --attempts 100000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/once-pcg.npz" --library-prefix 48 --indexed --indexed-reserve 10 --affine
```

The limit counts learned definitions in checkpoint order.
The one-pass fit above ranks them by estimated compression
savings. Other training methods can use a different order.
Original actions stay available. Zero hides every learned
definition. Omitting the flag keeps them all. The model
still prices actions over its entire trained vocabulary.

#### Repair a partial answer inside the same attempt limit

[Strict repair](../hypotheses/traced-learning-from-partial-solutions.md#repair-transfers-to-excluded-sources-within-a-narrow-cost-margin)
is an option for short searches. From the
`wandering-light` root with the setup and fit above,
compare on training tune using new output paths.

```bash
fragment_run run "$train" "$out/short.json" --slice tune --attempts 12500 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/once-pcg.npz"
fragment_run run "$train" "$out/repair.json" --slice tune --attempts 12500 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/once-pcg.npz" --repair
fragment_run audit "$train" "$out/repair-check.json" "$out/short.json" "$out/repair.json"
```

`--repair` sets aside 20% of `--attempts`, rounded
down. The usual join allowance comes out of the
remainder. After a miss, take programs that match
some examples and try replacing one subexpression
with another computed during this search. Keep
its values unchanged on successes and require a
different value on every failure. Replay the
surrounding program there. First full match wins.

`repair_attempts` counts replacements tested within
the total. `repair_scans` includes filtered candidates,
bounded by 32 times the ordinary budget.
`repaired` marks a submitted repair, which can
still fail hidden grading. Compare both time and
attempts. [On traced dev](../hypotheses/traced-learning-from-partial-solutions.md#the-solve-gain-on-dev-is-uncertain),
repair saved time at 12.5k but the solve gain
was uncertain and errors increased. Leave repair
off for the longer reference budgets.

#### Give inexpensive searches more attempts

The [live allocation study](../hypotheses/traced-compute-allocation.md#the-live-scheduler-fits-the-150k-budget-by-a-narrow-margin)
lets a request continue from the same chart when
its forward search has used few executions. To
try the experimental scheduler with the practice
rows and PCG model above, run from the
`wandering-light` root. The [frozen comparison](../hypotheses/traced-compute-allocation.md#the-practice-cutoff-does-not-improve-traced-dev)
saved time on dev without a clear solve gain.

```bash
fragment_run run "$train" "$out/extend-tune.json" --slice tune --attempts 100000 \
  --lift --joins .1 --lazy --cache-calls --refine-joins --delay-by-type \
  --model "$out/once-pcg.npz" --extend-to 400000 \
  --extension-history "$out/once.rows.jsonl"
fragment_run audit "$train" "$out/extend-check.json" "$out/extend-tune.json"
```

Use a practice history with the same starting budget.
The cutoff is the lower quartile of final execution
counts on practice rows that used the full forward
allowance. The default behavior without these options
is unchanged. To use a fixed cutoff replace
`--extension-history "$out/once.rows.jsonl"` with
`--extension-cutoff 45000`.

With these limits, a request reaching 90k forward
attempts gets 360k forward and 40k backward in total
if its execution count is at or below the cutoff.
Otherwise it goes straight to 10k backward. The
result records `prefix_executions` (null when the
decision was never needed) and `extended`. The cap
is per request and can exceed a fixed control.
Compare complete jobs on both clocks.

#### Compare the costs of complete training jobs

For the [smaller end-to-end comparison](../hypotheses/traced-selective-verification.md#a-shorter-dev-job-improves-from-6350-to-6583)
keep 100k attempts in practice for both variants. In
the dev command use `--attempts 50000` with the ordinary
fit and `--attempts 100000` with the selective fit. Include
both scheduling options throughout. Use separate outputs.
The published timing uses native builds cached across
processes. Check both clocks locally before assuming the
extra search fits. The additional probe takes time to
compile on a cold start.

For the [short comparison with identical scheduling](../hypotheses/traced-refining-examples.md#one-pass-still-wins-the-short-job-with-the-same-scheduler),
run the one-pass recipe with both options as above. Use
the following corrected control with the same variables
from the wandering-light root. The first two stages use
forward search. Only the last stage asks for corrections.

```bash
fast=(--lazy --cache-calls --delay-by-type)
backward=(--lift --joins .1 --refine-joins)
fragment_run run "$train" "$out/first.json" --slice mine --attempts 50000 "${fast[@]}"
fragment_run policy "$train" "$out/first.npz" "$out/first.rows.jsonl"
fragment_run run "$train" "$out/second.json" --slice mine --attempts 100000 \
  "${fast[@]}" --model "$out/first.npz" --skip-solved "$out/first.rows.jsonl"
harvest=("$out/first.rows.jsonl" "$out/second.rows.jsonl")
fragment_run policy "$train" "$out/learned-calls.npz" "${harvest[@]}" --library-size 96
fragment_run run "$train" "$out/third.json" --slice mine --attempts 100000 \
  "${fast[@]}" "${backward[@]}" --counterexamples --model "$out/learned-calls.npz" \
  --skip-solved "${harvest[@]}"
fragment_run policy "$train" "$out/corrected.npz" "${harvest[@]}" --library-size 96 \
  --lift --extend "$out/third.rows.jsonl"
fragment_run run "$dev" "$out/corrected-dev.json" --slice all --attempts 50000 \
  "${fast[@]}" "${backward[@]}" --model "$out/corrected.npz"
fragment_run audit "$train" "$out/practice-check.json" \
  "$out/first.json" "$out/second.json" "$out/third.json"
fragment_run audit "$dev" "$out/corrected-check.json" "$out/corrected-dev.json"
```

For the [long-budget comparison](../hypotheses/traced-counterexample-teacher.md#what-changes-with-a-long-deployment-budget)
add `--indexed` at deployment for every model. Use 1M for
the corrected learner, 1.5M for one pass and 3M for fixed
search. Keep the training commands unchanged.

For the [faster three-stage run](../hypotheses/traced-revising-practice.md#the-same-grades-with-faster-verification-and-fitting),
use a fresh output directory. Add `--selective-verification`
to all three `fragment_run run "$train"` commands and
`--optimizer pcg` to each `fragment_run policy` command.
Keep the corrections on the third stage. Leave dev and
audit commands unchanged. To compare whole jobs, add
the cost of the three training searches, the three fits
and the dev run, which includes grading. Time the
independent audits separately.

In the [updated comparison](../hypotheses/traced-revising-practice.md#what-faster-training-buys-on-traced-dev) run the original
and faster three-stage versions at the same limits first.
Also compare the one-pass recipe above with selective
verification and PCG. Only change `--attempts` in each
dev command. Use `--indexed` on all long deployments
and on none of the short ones. Each column below uses
a separate dev output and a separate audit.

| Deployment | Original three stages | Faster three stages | Spend savings | One pass within both costs of spending the savings | One pass covering those costs |
|---|---:|---:|---:|---:|---:|
| Short | 50000 | 50000 | 200000 | 500000 | 800000 |
| Long | 1000000 | 1000000 | 1100000 | 1500000 | 1750000 |

The limits are specific to this timing comparison.
Use the 1M faster version for a long reference. The
1.1M increase produced more errors at the same solve rate.

The [stream learner](../hypotheses/traced-stream-learning.md) starts from
fixed prices. It answers each training problem once. It fits prices on
past submissions after 12.5%, 25% and 50% of the shuffled source groups.
On the last update it can add learned functions. It needs the original
source index to keep equivalent questions together and to exclude groups
touching tune. Only the scheduler uses this file. Use the commands below
with the same setup as above.

```bash
sources="$main/checkpoints/traced-values-20261207/sources.jsonl"
fragment_run run "$train" "$out/stream.json" --slice mine --attempts 50000 \
  --lift --joins .1 --lazy --stream "$sources" --stream-seed 0 \
  --feedback submitted --stream-library 96 --save-stream "$out/half.npz"
fragment_run run "$train" "$out/control.json" --slice mine --attempts 100000 \
  --lift --joins .1 --lazy --stream "$sources" --stream-seed 0 --feedback fixed
fragment_run run "$dev" "$out/frozen.json" --slice all --attempts 50000 \
  --model "$out/half.npz" --lift --joins .1 --lazy
```

With `--feedback submitted` the grader measures success but the learner
sees every submitted path, even if wrong. Use `--feedback verified` for
a learner that gets the outcome. Drop `--stream-library` to learn
prices alone. The saved model is the one used for the last half of the
stream. Evaluation keeps it frozen. For end-to-end cost, time each
entire training invocation on the same machine and include setup,
grouping, learning and grading. The reported comparisons use the same
prebuilt native engine across policies.

For the [fixed-memory experiment](../hypotheses/traced-stream-statistics.md),
use `--uniform` to give every operation the same initial cost
except reads. Compare with a fixed stream using `--uniform` too.
With `--stream-ridge`, the updater keeps feature moments
and word frequencies. This controls learning memory only.
The runner still stores the task order and writes answers
for evaluation. By default these updates keep the vocabulary fixed.

```bash
fragment_run run "$train" "$out/moments.json" --slice mine --attempts 50000 \
  --lift --joins .1 --lazy --uniform --stream "$sources" --feedback submitted \
  --stream-ridge --save-stream "$out/ridge.npz"
fragment_run run "$dev" "$out/ridge.json" --slice all --attempts 50000 \
  --model "$out/ridge.npz" --lift --joins .1 --lazy --uniform
```

If the learner cannot know how long the stream will last,
add `--stream-doubling` to `--stream-ridge`. Updates begin
after a quarter of the vocabulary size in source groups,
rounded down with a minimum of one. Each successive prefix
is twice as long. The log uses previous group counts as stage
labels. The benchmark still prepares the order ahead of time
to keep duplicate sources together. As above, `--save-stream`
saves the predictor used for the last batch, if one was
learned. To deploy after the stream ends, add `--stream-final`
to a ridge run with `--save-stream`. This includes the last batch
in the exported prices and optional library. The summary records
this estimate as `final_update`. The `updates` list still describes
only policies used during the stream. No past answers are replayed.
Compare on fresh questions and leave this flag off to reproduce
the last active policy.

For another search engine, use `doubling_batches`
from `experiments.search_prices` on a group iterator. It only
reads the current batch.

To introduce new functions without retaining the answer archive,
use `--stream-grow LIMIT CAPACITY` together with `--stream-ridge`.
For example, start from the ridge command above and add
`--stream-doubling --stream-grow 96 1536`. For the smaller
table use `--stream-grow 96 384`. The first argument caps
the number of active functions. The second caps the table
of candidate patterns. Both are experimental. For an example
with anonymous features add `--stream-relations`.

After each answer, the learner expands any new calls back
into their original operations. It retains only recurring
patterns of up to eight tokens and their feature sums and
counters. Each update can replace the entire library. For
a training row use the definitions in `updates` at its
`stream_stage` to interpret a name like `learn-0`. A name
can mean something else in the next batch. The saved model
includes the definitions needed at inference. Use the same
dev command as for ridge. Avoid `--record-work` with growth
because it requires stable action IDs. See the
[experiment](../hypotheses/streaming-function-discovery.md).

To reproduce the [ungraded dev comparison](../hypotheses/streaming-function-discovery.md#functions-against-a-more-expensive-price-learner),
use the setup at the start of this section. Both solvers learn
prices from their own submissions. Only the first can add
functions. The second gets 25% more search at deployment.
Charge each training run to its own dev pass.

```bash
sources="$main/checkpoints/traced-values-20261207/sources.jsonl"
fragment_run run "$train" "$out/growing.json" --slice mine --attempts 50000 \
  --joins .1 --lift --lazy --uniform --stream "$sources" --stream-seed 0 \
  --feedback submitted --stream-ridge --stream-doubling --stream-final \
  --save-stream "$out/growing.npz" --stream-grow 96 1536
fragment_run run "$dev" "$out/growing-dev.json" --slice all --attempts 1000000 \
  --joins .1 --lift --lazy --uniform --indexed --model "$out/growing.npz"
fragment_run run "$train" "$out/static.json" --slice mine --attempts 50000 \
  --joins .1 --lift --lazy --uniform --stream "$sources" --stream-seed 0 \
  --feedback submitted --stream-ridge --stream-doubling --stream-final \
  --save-stream "$out/static.npz"
fragment_run run "$dev" "$out/static-dev.json" --slice all --attempts 1250000 \
  --joins .1 --lift --lazy --uniform --indexed --model "$out/static.npz"
```

For matched attempts set the last budget to `1000000`.
Repeat with `--stream-seed 1` and `--stream-seed 2` in
both training commands, using a fresh output directory
for each seed. The published solve rates average across
orders. Compare median costs after summing training and
evaluation for each order.

To remove numeric features from the prediction step, add
`--stream-relations` to the training invocation. This works
with the ridge estimator or with a full refit. The checkpoint
records the feature choice and restores it on load. The
[shared features](../experiments/relational_features.py)
describe shape, repeats and overlaps within and across
examples. A consistent renaming of leaves keeps predictions
unchanged. The executor still uses the original values.
See the [comparison](../hypotheses/traced-relational-transfer.md).

The same update can guide a different search engine. Use the
[NumPy estimator](../experiments/search_prices.py) with one
fixed-length feature vector per request. Each example is a path
that reached an observable goal. Use the costs in vocabulary
order. Keep a frozen snapshot while a batch is in flight.

```python
from experiments.search_prices import ActionMoments, prices

learner = ActionMoments(["left", "right", "stop"])
learner.observe([1, 0], ["left", "stop"])
learner.observe([0, 1], ["right", "stop"])
model = learner.estimate()
cost = prices(model, [1, 0])
```

`prices` returns twice the negative log probability. The traced
solver rounds and clips to [3, 24]. Pass no features for
marginal prices. `learner.nbytes` measures the numerical
statistics held between requests. Actions outside the vocabulary
carry no weight, e.g. input reads in the stack solver.

#### Use forecast memory

If an existing policy can forecast calls for the same requests
in another language, use those probabilities to measure
[request similarity](../hypotheses/learning-by-agreement-between-forecasts.md).
Supply the donor's positive marginal frequencies once. For each
request quote costs from its forecast before recording which
local actions the solver actually submitted.

From the `wandering-light` root run

```bash
uv run python - <<'PY'
from experiments.search_prices import ForecastMemory

memory = ForecastMemory(["left", "right"], reference=[0.2, 0.5, 0.3])
base = [6, 6]
first = [0.9, 0.0, 0.1]
memory.observe(first, ["read", "left", "left"])
cost = memory.prices([0.8, 0.1, 0.1], base)
assert cost[0] < cost[1]
print(cost)
PY
```

Use the same donor coordinates throughout the stream. No shared
function names or grades are needed. Each local call contributes
one forecast, including repeats. An unseen action gets neutral
weight before normalization. Memory grows with the product of
the two vocabulary sizes. This is an experimental option for
fixed initial costs. Keep the trained local policy when available.

#### Learn from typed function chains

For [typed function chains](../experiments/typed_prices.py),
build the learner with `ActionMoments(solver.names)` where
`solver = TypedSearch(basic_fns)` and `basic_fns` is from
`wandering_light.common_functions`. For each pair of
`TypedList` values compute
`row = solver.features(start, goal, relational=True)`.
Use uniform positive prices on the first batch. Later use
`np.rint(prices(model, row)).clip(3, 24).astype(int).tolist()`.
Compile `rules = solver.rules(goal.item_type, costs)` and run
`path, used = solver.solve(start, goal, rules, limit=256)`.
Feed each successful path to `learner.observe(row, path)`
and refresh the snapshot between batches. Pass `bound=False`
to `rules` to remove the type heuristic. Each actual call
counts, including failed calls. See the
[transfer experiment](../hypotheses/search-learning-across-machines.md)
for the stream order, cost controls and audit.

To turn observed two-step cycles into backward search, create
`cycles = Cycles()` from the same module and pass `observe=cycles`
to `solve` during the first 12.5% of the discovery stream.
For parallel collectors add up their `trials` and `returns`
counters after the batch. Freeze `undo = cycles.inverses()`.
For subsequent requests use

```python
path, used = solver.solve(
    start, goal, rules, limit=1024, costs=costs, inverses=undo,
    reverse_cap=128, steps=8,
)
```

Keep the same function order and pass the same costs to
`rules` and `solve`. A backward guess must reproduce
the target search key under the proposed forward action.
At a join, the solver replays the suffix on the state actually
reached by the prefix. This checks distinctions the key can
lose, such as dictionary insertion order. Reverse exploration
and suffix replay both spend the shared call budget. The
first verified join may cost more than the cheapest program. See the
[reversal experiment](../hypotheses/learning-to-undo-search.md).

To fit once more on all the submissions after the stream, run the
stream with prices alone. This keeps every path in the original
vocabulary. The final fit can then induce functions from the complete
history. Both steps below ignore the grades.

```bash
fragment_run run "$train" "$out/prices.json" --slice mine --attempts 50000 \
  --lift --joins .1 --lazy --stream "$sources" --feedback submitted
fragment_run policy "$train" "$out/self.npz" "$out/prices.rows.jsonl" \
  --lift --library-size 96 --feedback submitted
fragment_run run "$dev" "$out/self.json" --slice all --attempts 50000 \
  --model "$out/self.npz" --lift --joins .1 --lazy --solve-ms 20 --timed-joins
```

`policy` defaults to verified paths. With `--feedback submitted` it uses
the first submitted path per training problem and omits the failure
statistic. Start with searches that used only the shown examples.
Changing the fitting option cannot undo feedback used by an earlier
search, for example with `--counterexamples`.

For [counterexample training](../hypotheses/traced-counterexample-teacher.md),
start from the library above. When an answer fits the shown pairs but fails
a held-out **training** pair, append that pair and restart on the remaining
attempts. Prices always use the original shown pairs. The final program
must pass the full grader. This option runs only on `--slice mine` with
a first-fit search and an attempt cap.

Add `--counterexamples --feedback verified` to a mining stream for
one-pass correction. Only a verified final program teaches a later batch.
The top-level rows and `summary` describe training outcomes. Work counters
cover the original solve and all restarts together. Each row's `first`
records the original submission on shown pairs and its own work and grade.
Use `first_summary` for first-answer accuracy. Replay those submissions with
`fragment_run audit "$train" "$out/first-audit.json" "$out/stream.json" --first`.

```bash
fragment_run run "$train" "$out/corrected.json" --slice mine --attempts 100000 \
  --model "$out/library.npz" --lift --joins .1 --lazy --counterexamples \
  --skip-solved "$out/mine1.rows.jsonl" "$out/mine2.rows.jsonl"
fragment_run policy "$train" "$out/student.npz" \
  "$out/mine1.rows.jsonl" "$out/mine2.rows.jsonl" --library-size 96 --lift \
  --extend "$out/corrected.rows.jsonl"
```

`--extend` preserves the original dictionary. It adds the first verified
path in that vocabulary per remaining problem and rescales the combined
word counts to the original total weight. Use the same initial mining
files in the same order so learned names have the same meaning. This
refits the word prices, leaving optional failure penalties unchanged.
Use `--model "$out/student.npz" --lift --joins .1 --lazy` on new tasks.
The student never asks for a counterexample.

To [learn the backward search itself](../hypotheses/traced-synthesizing-inverses.md),
generate inverse problems on the training split. For example, given the
result of concatenation and the first list, ask the ordinary solver how
to recover the second list. It uses only the model's vocabulary, with
fixed search prices. The normal student sets prices during deployment.

```bash
fragment_run inverses "$train" "$out/inverses.json" --lift --model "$out/student.npz"
fragment_run run "$train" "$out/backward.json" --slice tune --attempts 50000 \
  --lift --model "$out/student.npz" --lazy --cache-calls \
  --joins .1 --inverses "$out/inverses.json"
```

`--inverses` uses the entire join allowance for learned procedures.
Omit it to use the original handwritten joins. Omit both join options
for forward search only. A guess and its forward check each consume
one attempt. A procedure can fail on a new request. Checking the
original operation on every visible example is required for a join
to succeed. Each rule stores the forward definition with its name,
so a later library can safely reuse a name for a different function.
The summary records unavailable rules. `inverse_rule` is a zero-based
index in the original menu, even after a library update. On the indexed
route, `indexed_inverse_rules` gives these indices by subproblem for
the returned program. Discovery excludes tune, non-training rows and
the world-v3 dev manifest. Pass only the training side of each fold
to the discovery command when testing transfer.

#### Scheduling forward and backward work

For [delays based on the first possible use](../hypotheses/traced-refining-examples.md#the-price-of-using-a-value-predicts-when-to-finish-evaluating-it),
add `--delay-by-type` with `--lazy` during practice
and deployment, or use
`Solver(words, lazy=True, delay_by_type=True)`.
This works with or without `--refine-joins`.
Leave `--timed-joins` off. Each search uses the
current prices to find the cheapest operation
taking a list or an integer. Binary operations
also have to pay for the other input. A candidate
still gets its chance to match the target right
away. Full evaluation for later reuse waits until
a consumer could afford it. A backward query can
ask for it sooner. Keep the attempt limits fixed
to check the decisions. Deadlines and arena limits
can still change the outcome.

To [defer work on candidate arguments](../hypotheses/traced-refining-examples.md#deferred-work-pays-for-a-longer-search),
add `--refine-joins` alongside `--lazy --joins .1`
for practice and deployment. In Python use
`Solver(words, lazy=True, refine_joins=True)`
and set `joins=.1` on `solve`. This works with
either join menu and with `--early-joins`. Use
an attempt reserve. `--timed-joins` restricts
lookups to columns that are already complete.

When a backward step asks for an argument, run
each pending candidate only until its first
disagreement. Keep the group sharing that answer
in order for a later request. Only a match on
every example qualifies. Compare programs and
attempt charges at a fixed attempt limit.
`executions` and `retained` can fall. Deadlines
and memory limits can also change which search
finishes.

For [one early check](../hypotheses/traced-synthesizing-inverses.md#the-cost-and-accuracy-of-checking-before-the-end)
add `--early-joins` alongside `--lazy --joins .1`. Use an attempt
budget without `--solve-ms`. This works with either join menu.
After 20% of the forward allowance, the solver tries up to 20%
of the join reserve. A miss leaves the unspent reserve for the
end. A hit can end the search before a better answer turns up.
At 1M on excluded training sources, deployment used 21.58%
less CPU and 14.57% less elapsed time. Solve rate fell from
76.42% to 76.16%. The default still waits until the end.
`join_attempts` includes `early_join_attempts`.
`early_joined` records any early native hit, even in a subcall
or an answer later replaced by replay or correction.

To [learn backward steps without prior tasks](../hypotheses/traced-learning-without-requests.md),
generate small values by running the operations themselves. For each
missing operand try a single operation on the goal and optionally the
known operand. Validate on fresh arguments. The discovery command
needs neither a payload nor a price model.

```bash
fragment_run explore --output "$out/explored.json" --seed 0
fragment_run run "$train" "$out/explored-tune.json" --slice tune --attempts 50000 \
  --lift --uniform --lazy --cache-calls --joins .1 --inverses "$out/explored.json"
```

The first command uses equal prices and the lifted vocabulary. Keep
the learned rules when a price model changes by passing the same
`--inverses` file. To compare against forward search, remove both
`--joins` and `--inverses`. Include the exploration job in costs once.

To reproduce the [frozen dev run with ungraded submissions](../hypotheses/traced-learning-without-requests.md#before-frozen-dev-transfer-2026-12-25-pacific),
use the same `explored.json` as above. The stream learns its own
function library. The source file keeps related training requests
together. Only the solver's submitted programs enter the update.

```bash
sources="$main/checkpoints/traced-values-20261207/sources.jsonl"
fragment_run run "$train" "$out/online.json" --slice mine --attempts 50000 \
  --lift --lazy --uniform --cache-calls --joins .1 --inverses "$out/explored.json" \
  --stream "$sources" --stream-seed 0 --feedback submitted --stream-ridge \
  --stream-doubling --stream-grow 96 1536 --stream-final --save-stream "$out/online.npz"
fragment_run run "$dev" "$out/frozen.json" --slice all --attempts 1000000 \
  --lift --lazy --uniform --cache-calls --joins .1 --inverses "$out/explored.json" \
  --model "$out/online.npz" --indexed
fragment_run audit "$dev" "$out/frozen-audit.json" "$out/frozen.json"
```

Use fresh paths for stream seeds 1 and 2. Keep the discovery seed
at 0. For learned prices alone remove `--stream-grow 96 1536`.
For handwritten joins remove `--inverses` in both training and
evaluation. For forward search also set `--joins 0` in both.
Always use the model trained with the matching search. The indexed
fallback runs only at deployment. For each order sum discovery,
training and one deployment before comparing median CPU and elapsed.
Include ordinary grading. Time the independent audit separately.

To [learn from visible requests alone](../hypotheses/traced-practice-horizon.md#practice-without-any-solution-metadata-beats-longer-search),
reuse the `explored.json` above. Start with equal operation
prices. A program that fits the visible examples is a training
signal even if it would fail an unseen example.

```bash
fragment_run run "$train" "$out/requests.json" --slice mine --attempts 25000 \
  --lift --uniform --lazy --cache-calls --joins .1 --inverses "$out/explored.json" \
  --feedback ungraded --stream-by-id --stream-seed 0 --stream-ridge \
  --stream-doubling --stream-grow 96 1536 --stream-final --save-stream "$out/requests.npz"
fragment_run run "$dev" "$out/requests-dev.json" --slice all --attempts 100000 \
  --lift --uniform --lazy --cache-calls --joins .1 --inverses "$out/explored.json" \
  --model "$out/requests.npz"
fragment_run audit "$dev" "$out/requests-audit.json" "$out/requests-dev.json"
```

For the [cheaper replay and the longer dev run](../hypotheses/traced-refining-examples.md#cheaper-backward-requests-also-transfer-to-dev),
use a fresh output directory with the same explored
rules. Add `--refine-joins` to **both** run commands
above. Keep the training limit at 25k. Retain 100k
on dev to reproduce the original answers, or change
only its `--attempts` to `125000` for the higher
solve rate. Use separate output names for the dev
files and audit each. The longer run also returns
more wrong answers.

For [the faster version at 125k](../hypotheses/traced-refining-examples.md#type-delays-transfer-to-dev-but-more-search-barely-changes-solves),
keep the same 25k practice and add
`--refine-joins --delay-by-type` to both runs.
Set `--attempts 125000` on dev. The extra option
preserved every answer at this limit. The 150k
comparison changes only that final attempt limit.

`--stream-by-id` reads just the request fields below. It
numbers source IDs in order of first appearance, keeps
variants of an ID together, excludes tuning and shuffles
the groups using the given seed. Different IDs sharing
a solution stay distinct. Keep evaluation sources disjoint
before training. The recorded timing included separately
writing the visible pairs and an equivalent ID order.
To reproduce the other orders change the training seed
to 1 or 2 and use new output paths. Keep discovery fixed.

For [practice without grading](../hypotheses/traced-practice-horizon.md#replaying-practice-without-access-to-grades-2026-12-26-pacific),
separate the preparation of the order from the input to the
learner. It needs only `behaviour`, `split` set to `train`,
`inputs` and `outputs` on each line. A second file maps each
source ID (the part before the final `@`) to an integer rank.
Equal ranks group duplicates. Sorting ranks before the seeded
shuffle preserves the usual stream order.

On the benchmark the grouping step knows the original solutions.
Prepare the files once from the repo root. Include the grouping
cost when comparing methods that have to derive the schedule.

```bash
uv run python - "$train" "$sources" "$out" <<'PY'
import gzip, json, sys
from pathlib import Path
from experiments.traced_values.carve import solution_groups

payload, sources, out = map(Path, sys.argv[1:])
with sources.open() as f:
    groups = solution_groups(map(json.loads, f))
rank = {g: i for i, g in enumerate(sorted(set(groups.values())))}
with (out / "order.jsonl").open("x") as f:
    for name, group in groups.items():
        print(json.dumps(dict(id=name, rank=rank[group])), file=f)
with gzip.open(payload, "rt") as src, gzip.open(out / "shown.jsonl.gz", "xt") as dst:
    for row in map(json.loads, src):
        if row["split"] == "train":
            print(json.dumps({k: row[k] for k in ("behaviour", "split", "inputs", "outputs")}), file=dst)
PY
fragment_run run "$out/shown.jsonl.gz" "$out/practice.json" --slice mine --attempts 50000 \
  --lift --uniform --lazy --cache-calls --joins .1 --inverses "$out/explored.json" \
  --stream "$out/order.jsonl" --feedback ungraded --stream-seed 0 --stream-ridge \
  --stream-doubling --stream-grow 96 1536 --stream-final --save-stream "$out/practised.npz"
```

For a shorter stream add `--stream-batches 5` to the training
command. This includes the last batch in the exported model.
Use the model in a fresh deployment as above. The practice rows
carry no scores. To check their programs separately run
`fragment_run audit "$train" "$out/practice-audit.json" "$out/practice.json"`.
The missing recorded grades are expected.

To [continue learning on new requests](../hypotheses/traced-learning-during-service.md#one-update-improves-the-remaining-answers),
save the ridge statistics and candidate table too. Here is a
training-only example using the visible pairs and ranks above.
Use fresh files. Split by source group before serving, since
the checkpoint keeps no list of past requests. The example
uses a simple rank split and practises on a prefix of the first file.
The experiments used the archived
training folds.

```bash
uv run python - "$out" <<'PY'
import gzip, json, sys
from pathlib import Path

out = Path(sys.argv[1])
with (out / "order.jsonl").open() as f:
    ranks = {r["id"]: r["rank"] for r in map(json.loads, f)}
with (
    gzip.open(out / "shown.jsonl.gz", "rt") as rows,
    (out / "start.jsonl").open("x") as start,
    (out / "later.jsonl").open("x") as later,
):
    for line in rows:
        source = json.loads(line)["behaviour"].rsplit("@", 1)[0]
        (start if ranks[source] % 3 else later).write(line)
PY
stream_flags=(--slice mine --lift --uniform --lazy --cache-calls
  --stream "$out/order.jsonl" --feedback ungraded --stream-seed 0
  --stream-ridge --stream-doubling --stream-grow 96 1536 --stream-final)
fragment_run run "$out/start.jsonl" "$out/start.json" "${stream_flags[@]}" \
  --attempts 50000 --stream-batches 3 --save-stream-state "$out/start-state.npz"
fragment_run run "$out/later.jsonl" "$out/later.json" "${stream_flags[@]}" \
  --attempts 100000 --joins .1 --inverses "$out/explored.json" \
  --resume-stream "$out/start-state.npz" --save-stream-state "$out/later-state.npz" \
  --save-stream "$out/later-prices.npz"
```

Use the same vocabulary, feature settings and table limits.
The resumed solver computes prices immediately and refreshes
once the total number of groups served doubles, counting the
actual prefix saved. A truncated final batch counts too.
`--stream-final` includes the last observations in the export.
A stream that learns nothing from a cold start has no estimate
to export. For frozen use pass the separate prices file to
`--model`. A saved state can resume a stream or contribute
to a new combined policy.

**Retry after learning from other requests.** If
answers can wait until the end of the file, add
`--retry-attempts` to an ungraded ridge stream. For
example, use the later requests above in a fresh run.

```bash
fragment_run run "$out/later.jsonl" "$out/retry.json" --slice mine \
  --attempts 10000 --retry-attempts 25000 --lift --uniform --lazy \
  --cache-calls --joins .1 --inverses "$out/explored.json" \
  --feedback ungraded --stream-by-id --stream-seed 0 \
  --stream-ridge --stream-doubling --stream-grow 96 1536 \
  --save-stream "$out/retry-prices.npz"
```

First submissions train the model. After the final fit, each
unanswered request gets a fresh 25k budget with the new model.
Workers reuse evaluations of unchanged functions on the same
inputs. Add `--review-answers early` or `--review-answers all`
to also revisit submissions in the first half or throughout
the queue at 10k. Keep the new answer only when found in
strictly fewer attempts. The model remains frozen throughout
retries and reviews. Export is optional. Input IDs must be
unique.

For long queues add `--recompute-retries`. Workers keep
the requests and discard their cached evaluations between
passes. This costs extra CPU but can [substantially lower
peak memory](../hypotheses/traced-unfinished-requests.md#retaining-the-question-is-sometimes-enough).
The memory cap applies to either mode.

The output is ordered by arrival after grouping and shuffling.
Look for `first_pass` on retried rows, `review_candidate` on
reviewed rows and `menu_stage` to interpret dynamic names.
Stage zero uses the base vocabulary. The final stage is
`deferred.retry_stage` when there is a final fit. Intermediate
menus are in `updates`. Use `deferred.total_work` for all
searches and `deferred.pending_bytes` for native capacity
held between passes. Measure whole-job time and peak memory
separately. Until reviews finish the partial file contains
first attempts. Only complete runs can be scored. See the
[queue comparison](../hypotheses/traced-unfinished-requests.md#updating-the-retry-policy-beats-working-longer-with-the-old-one).

**Combining independent learners.** Start with disjoint
histories. Using the files above, train on the second part
from scratch. Do not combine `start-state.npz` with
`later-state.npz`. The latter already includes the former,
and merging adds shared evidence twice.

```bash
fragment_run run "$out/later.jsonl" "$out/independent.json" "${stream_flags[@]}" \
  --attempts 25000 --joins .1 --inverses "$out/explored.json" \
  --save-stream-state "$out/independent-state.npz"
fragment_run merge "$out/start-state.npz" "$out/independent-state.npz" "$out/pooled.npz"
fragment_run run "$train" "$out/pooled-tune.json" --slice tune --attempts 100000 \
  --lift --uniform --lazy --cache-calls --joins .1 --inverses "$out/explored.json" \
  --model "$out/pooled.npz"
```

[`merge`](../experiments/traced_fragments/merge.py)
requires compatible vocabulary, features and table sizes.
It exports a frozen model. The learned names can change
because it ranks the combined definitions again. Merging
cannot restore discarded candidates. This example uses
the simple split above. The [routing comparison](../hypotheses/traced-merging-skills.md#sharing-beats-live-routing-at-covered-cost)
trained on separate output types with 25k searches and
compared on unseen training generators.

The [work filter](../hypotheses/traced-expression-grammar.md#a-lighter-filter-on-held-out-groups)
is optional. To learn it during the same correction pass, add
`--record-work "$out/work.npz"` to the training search and
`--work-profile "$out/work.npz"` to the student fit above.
Use fresh output names for a new run. The policy contains the
resulting filter. When loaded, it skips costly operation pairs
absent from the training solutions. By default the filter covers
35% of the work on those unused pairs. Reads, newly introduced
operations and final joins stay available. A combination needed
for a new solution may be skipped. On dev this [saved time but lost
solutions](../hypotheses/traced-expression-grammar.md#dev-test-with-a-frozen-filter)
at 50k and 1M attempts. To keep the original search
space, fit without the profile. Generate the profile inside the same
training fold. A family restriction on a later fit cannot remove
work collected on other families. Profiles can also be recorded
during a price-only training stream and used with its final
`--feedback submitted` fit. On that frozen refit the filter
[kept dev accuracy and reduced elapsed time](../hypotheses/traced-stream-learning.md#fixed-vocabulary-on-dev)
at 50k. This result does not extend to ridge or to end-to-end
latency while collecting work profiles.

For the [long-budget dev comparison](../hypotheses/traced-counterexample-teacher.md#what-survives-at-a-long-budget),
use the same attempts and list decomposition for both policies. Add
`--solve-ms 1500 --timed-joins` to both for the deadline comparison
and change the output names.

```bash
fragment_run run "$dev" "$out/earlier-long.json" --slice all --attempts 1000000 \
  --lift --joins .1 --indexed --model "$policy"
fragment_run run "$dev" "$out/student-long.json" --slice all --attempts 1000000 \
  --lift --joins .1 --indexed --lazy --model "$out/student.npz"
```

For the [single-pass cost comparison](../hypotheses/traced-counterexample-teacher.md#training-and-one-dev-pass),
add `--lazy` to both mining searches and skip prior successes
in the second, as in the cheaper rebuild above. Use the same
built native library for all jobs. The recorded run sets
`CXX` to `.venv/bin/python $main/checkpoints/traced-open-20261220/launch/native_cache.py`
to reuse the build on the evaluation machine. Without that
local cache, process time also includes a fresh C++ build.
Keep the grader and launcher inside the timed jobs.

```bash
fragment_run run "$dev" "$out/price-long.json" --slice all --attempts 1000000 \
  --lift --joins .1 --indexed --lazy --model "$out/p2.npz"
fragment_run run "$dev" "$out/functions-long.json" --slice all --attempts 1000000 \
  --lift --joins .1 --indexed --lazy --model "$out/library.npz"
fragment_run run "$dev" "$out/fixed-long.json" --slice all --attempts 2000000 \
  --lift --joins .1 --indexed --lazy
fragment_run run "$dev" "$out/fixed-extra.json" --slice all --attempts 2500000 \
  --lift --joins .1 --indexed --lazy
```

For the [comparison with extra search](../hypotheses/traced-counterexample-teacher.md#cold-comparison-to-extra-search-by-the-original-learner),
rerun `price-long` with `--attempts 1250000` and
`--attempts 1500000`, using separate output files.
The latter covers both measured costs of training with
corrections and running `student-long`.

For each learner sum the training and deployment costs
within a run order, then take the median over orders.
Charge each model its own first search, first fit and
second search. Charge the earlier model only its own
final fit and the library model only the library fit.
The corrected student pays for the full library recipe
plus the correction search and student fit. Fixed prices
pay for deployment only. Match on both CPU and elapsed
time.

To reproduce the [higher-budget comparison](../hypotheses/traced-open-search.md#delaying-execution-on-traced-dev)
with the two models above, keep the grade separate from search time.

```bash
fragment_run run "$dev" "$out/earlier.json" --slice all --attempts 50000 \
  --lift --joins .1 --model "$policy"
fragment_run run "$dev" "$out/delayed.json" --slice all --attempts 75000 \
  --lift --joins .1 --model "$out/library.npz" --lazy
fragment_run compare "$out/earlier.json" "$out/delayed.json" "$out/pair.json"
```

For the 20 ms comparison, use `--attempts 50000 --solve-ms 20 --timed-joins`
on both solvers. To isolate learning, keep `--lazy` on both and omit
`--model` on the fixed-price control. Each run needs a fresh output name.

For the paired 50k readout and independent replay, use these commands.
The optional `--mine` in the audit checks whether any complete training
program solves each task. It can take longer than search.

```bash
fragment_run run "$dev" "$out/control.json" --slice all --attempts 50000 --lift --joins .1
fragment_run run "$dev" "$out/refit.json" --slice all --attempts 50000 --lift --joins .1 \
  --model "$out/p2.npz"
fragment_run audit "$dev" "$out/audit.json" "$out/control.json" "$out/refit.json" \
  --mine "$out/mine1.rows.jsonl" "$out/mine2.rows.jsonl"
fragment_run compare "$out/control.json" "$out/refit.json" "$out/delta.json" \
  --mine "$out/mine1.rows.jsonl" "$out/mine2.rows.jsonl" --audit "$out/audit.json"
```

#### Learn a missing function from its callers

The [repair experiment](../hypotheses/traced-learning-from-callers.md#reusing-functions-saved-time-across-teachers)
gives the solver a partial program. Here the first
caller computes `sum(xs) - sum(f(xs))`. Only its final
answers are given. Another caller then asks for
`sum(f(xs))`. Run from the `wandering-light` root.

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - <<'PY'
from experiments.traced_fragments.callers import CallSite, RepairMemory
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary
from wandering_light.macro_actions import expand_program

def ops(source):
    return tuple(expand_program(source.split()))

words = [w._replace(cost=11) for w in vocabulary(lift=True)]
solver = Solver(words, cache_calls=True)
memory = RepairMemory(solver)
diff = CallSite("l", before=ops("dup sum swap"), after=ops("sum sub"))
xs = ["(3 6 8 10)", "(7 14 21 28 35)", "(1 2 4 5)",
      "(3 6 9 12 15)", "(-3 -6 12 18)", "(11 15 -29 -26)"]
ys = ["9", "21", "0", "45", "21", "15"]
a = memory.repair("f", diff, xs, ys, attempts=25000)
total = CallSite("l", after=ops("sum"))
b = memory.repair("f", total, ["(3 5 7)", "(6 4 9)"], ["12", "4"], attempts=25000)
assert a.component and b.reused and a.component == b.component
assert b.program == total.fill(a.component)
print(solver.solve(xs, ys, callers=[diff] * len(xs), attempts=25000)["actions"])
PY
```

Here the component removes multiples of three. A
`CallSite` consumes one or two stack values, deepest
first (`i` for integer, `l` for list), and produces
one. Place the hole outside quotations. Use expanded
mark-28 instructions on either side. Supply a stable
name and signature to share implementations. If names
are unavailable, pass `None` as the name throughout
to try [every known function of that input type](../hypotheses/traced-learning-from-callers.md#reuse-survives-hiding-the-names).
Memory
tries the most recently successful first, then searches
on a miss. Every returned program passes the current
examples with the fast VM’s 2,048 fuel limit on the
full program per example. The reference interpreter can
accept longer runs. With several candidate bodies, the
memory tests a short example first. A later request
can still expose a wrong implementation.

For joint constraints, pass one site per example to
`solver.solve`. Sites may differ in code and initial
stack height. The returned `program` implements the
missing function. `repair` returns both
`component` and the complete `program`. Caller search
uses plain forward expansion. When requesting multiple
fits, whole-program replay may discard proposals after
the search reaches its limit.

#### Teach functions from examples

The [teaching experiment](../hypotheses/traced-teaching-by-example.md#more-inventions-recovered-with-every-new-teacher)
uses successful programs in two ways. It counts the operations
they use to decide what to try next. It also makes each learned
function available in later rounds. Try it from the
`wandering-light` root.

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - <<'PY'
from wandering_light.stack_machine import Int
from experiments.traced_fragments.words import vocabulary
from experiments.traced_fragments.teach import Lesson, teach
from experiments.traced_fragments.probe import Probe

words = [w for w in vocabulary() if w.name in {"pack2", "sum"}]

def examples(k):
    return [((Int(x),), Int(k * x)) for x in (-3, 1, 5, 8)]

lessons = [Lesson("fourfold", "i", examples(4)), Lesson("double", "i", examples(2))]
four, two = teach(words, lessons, limits=(4, 16))
print(two.actions, four.actions)
assert Probe()(four.word.body, [(Int(17),)]) == [Int(68)]
PY
```

The pupil first discovers `pack2` followed by `sum` on two
copies of the input. In the next round `four.actions` is
`('copy-0', 'double', 'double')`. The returned `word.body` is
expanded and runs without the learned names.

Pass ordered pairs of argument stacks and expected values to
[`Lesson`](../experiments/traced_fragments/teach.py). The signature
lists the arguments from deepest to top, with `i` for integer and
`l` for list. `teach` returns outcomes in lesson order. `shown` gives
the indices disclosed to search, starting with the first example
and the first different output if available. A failing example
joins the next attempt, up to 12 shown. The search limits are
cumulative per lesson including retries. Check `word is not None`
before use. Check on fresh arguments too. Success means agreement
on the supplied examples. Set `count=False` to keep the initial
prices or `reuse=False` to withhold new calls. The routine keeps
no state between invocations.

#### Keep learned calls when operations disappear

The [transfer learner](../experiments/traced_fragments/migrate.py)
asks the old machine for examples of operations
used by earlier solutions. The student gets
their signatures, prices and examples. It tries
to implement them using only the operations it
still has. It adds an example when a proposed
program fails elsewhere on the panel.

For example, remove the increment operation
and give the student only addition and a
constant. Run from the `wandering-light` root.

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - <<'PY'
from experiments.traced_fragments import library, migrate, policy
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.stream import Shown
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_machine import Int

old = {w.name: w for w in vocabulary()}
survivors = [old["1"], old["add"]]
lessons = migrate.demonstrate([old["inc"]])
archive = [
    (Shown(str(n), "train", (str(n),), (str(n + 2),)), ["copy-0", "inc", "inc"])
    for n in range(10)
]

recovered = migrate.recover(survivors, lessons, attempts=100_000)
menu, kept = migrate.transfer(survivors, recovered, archive)
assert kept == archive
inc = recovered["inc"]
assert inc.word is not None and "inc" not in inc.actions
assert Probe()(inc.word.body, [(Int(73),)]) == [Int(74)]

paths, inventions, _ = library.compress_paths(kept, 96, base_words=menu)
words = menu + library.learned_words(inventions)
model = policy.fit_pcg(library.counts(paths), words, 16)
PY
```

Use a stable name for each operation. Keep the
same order of `words` when using the price model.
For a real archive use verified training paths
with the original shown requests. Give
`demonstrate` only the missing words used in
those paths. In the [measured comparison](../hypotheses/traced-recovering-operations.md#the-most-useful-repairs-remain-callable)
the instructor used the lifted vocabulary with
a uniform initial price. The student pays
the attempt limit separately for each missing
word, including retries. A constant has to run
on the empty stack.

`recover` returns a mapping from name to
`Outcome`. Check `word is not None` before
using a repair. It can disagree on new inputs.
A full replay uses the probe's smaller fuel
budget and can reject an expensive valid
solution. `transfer` assumes intact operations
kept their meanings. It checks affected programs
on the original shown examples, both with the
new calls and with their definitions substituted.
A failed check leaves that program out of the fit.

#### Keep learned prices without keeping practice tasks

Use the [portable policy](../experiments/traced_fragments/portable.py)
with a standard conditional model from
[the one-pass learner](#run-the-one-pass-learner-on-training-tune).
From the `wandering-light` root, with the same
`$out` and a fresh destination file, try a
machine with no increment operation.

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - "$out" <<'PY'
import sys
from pathlib import Path
from experiments.traced_fragments import policy, portable
from experiments.traced_fragments.search import Solver
from experiments.traced_fragments.words import vocabulary

folder = Path(sys.argv[1])
target = folder / "portable.npz"
base = vocabulary(lift=True)
portable.save(target, folder / "learner.npz", base)

# From here on, only the file and the surviving operations are needed.
available = [w for w in base if w.name != "inc"]
menu, model, repairs = portable.restore(target, available, attempts=100_000)
cost = policy.Policy(menu, model, strength=1, condition=True)
solver = Solver(menu, lazy=True, cache_calls=True, delay_by_type=True)
inputs, outputs = ("3", "-1", "6"), ("4", "0", "7")
answer = solver.solve(inputs, outputs, costs=cost(inputs, outputs), attempts=100_000)
print(answer["program"])
PY
```

Give `save` the original base menu in fitted
order. The file keeps price arrays, references
to operations in invented functions and
synthetic test answers. The default assumes
some operations never appeared in training.
It omits tests for operations tied at the
minimum prior unless an active function uses
them. Set `examples="all"` for a dense model
or `"none"` to store only the policy.

Use the same example generator and keep
surviving names and semantics stable. To skip
repair use `repair=False`. Each attempted
replacement has its own budget. Check
`repairs[name].word` for success. Missing
dependencies remove a function from the
returned menu and model together. Keep these
in the returned order. Only the standard
prices transfer. Train stopping or risk
estimates separately. [The transfer study](../hypotheses/traced-recovering-operations.md#the-policy-and-tests-work-without-the-practice-archive)
used uniform initial costs on both machines.

#### Recognize a call without its name

Build a [query plan](../experiments/diagnostic_queries.py)
from earlier responses on each signature. Use it after
losing the old machine. From the `wandering-light` root,
try an unfamiliar function that first looks like a match.

```bash
uv run python - <<'PY'
from experiments.diagnostic_queries import build_plans

sig = (int,)
panel = [(x,) for x in (-2, -1, 0, 1, 2)]
old = {"magnitude": abs, "negate": lambda x: -x, "double": lambda x: x * 2}
rows = {name: [fn(*args) for args in panel] for name, fn in old.items()}
plan = build_plans({sig: panel}, {sig: rows}, strategy="compose")[sig]

# Only the responses of the new function are visible to the planner.
assert plan.identify(lambda args: abs(*args)).candidates == ("magnitude",)

def square(args):
    return args[0] ** 2

assert plan.identify(square, checks=0).candidates == ("magnitude",)
assert not plan.identify(square).candidates
PY
```

Inputs are tuples of hashable values. Encode a failed
call as `None`. Pass `kind=` to supply your own type
labels. Each query tries to minimize the expected
number of remaining names under a uniform prior.
`checks=0` stops when the remaining names agree
on the entire panel. The default adds up to two
checks. `Match.asked` records the panel indices.
A match on these inputs can fail elsewhere.

The default strategy, `"diverse"`, tries inputs with
many different responses. `"compose"` uses recorded
calls to simulate alternatives. An unknown intermediate
value gives no evidence. [The better strategy varied
by machine](../hypotheses/traced-identifying-a-changed-machine.md#old-response-tables-teach-challenges-on-a-different-machine).
The planner keeps every surviving name. Binding one
of them to executable code is a separate decision.

#### Move a stack policy when operations have new names

Use [rebind](../experiments/traced_fragments/rebind.py)
before [restoring the policy](#keep-learned-prices-without-keeping-practice-tasks).
Run this example from the `wandering-light` root.

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - <<'PY'
from experiments.traced_fragments import rebind
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.words import vocabulary

old = [w for w in vocabulary() if w.name in {"add", "sub"}]
catalog = rebind.observe(old)

# Only the new machine knows what the handles do.
code = {7: ("swap", "sub"), 3: ("add",)}
vm = Probe()

def call(handle, operands):
    return vm(code[handle], [operands])[0]

bound = catalog.bind({7: "ii", 3: "ii"}, call, code.__getitem__)
assert bound.bindings == {"sub": (7, True), "add": (3, False)}
assert [w.name for w in bound.words] == [w.name for w in old]
PY
```

Observe the original base menu before losing access
to it. The catalog retains descriptors and a test
plan. Each new handle declares its argument types
in stack order, with `i` for integer and `l` for
list. A failed call returns `None`. The executor
supplies code after matching. A true flag in
`bindings` inserts a swap before that call.

Pass `bound.words` to `portable.restore(path, bound.words)`
if at least one operation matched. The first
matching name wins by default. `aliases=True`
keeps all consistent names, choosing the first
handle per name. Inspect ties and query positions
in `bound.matches`. For a known subset use
`checks=0` to reproduce the [transfer
comparison](../hypotheses/traced-identifying-a-changed-machine.md#a-learned-policy-survives-the-loss-of-operation-names).
The default adds up to two checks. The tests
cannot guarantee the same behavior on future inputs.

#### Learn to combine two answers

For a function of a list, can we combine its answers
on two adjacent pieces to get the answer on the whole?
Try [learning a binary operation](../hypotheses/traced-learning-to-merge-answers.md)
from the behavior of a program for one plus the sum
of absolute values. Run from the `wandering-light` root.

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - <<'PY'
from wandering_light.macro_actions import expand_program
from wandering_light.stack_machine import Int, Lst
from experiments.traced_fragments.probe import Probe
from experiments.traced_fragments.reductions import learn_merges
from experiments.traced_fragments.words import vocabulary

program = tuple(expand_program("[ abs ] map sum inc".split()))
words = [w for w in vocabulary() if w.name in {"add", "mul", "dec"}]
practice = [[1, 2, 4, 2], [-1, 0, -3, 2]]
fresh = [[2, -3, -4, 7], [0, 0, 0, 0]]
fit = learn_merges(words, {"combine": program}, practice, check=[fresh])["combine"]
assert fit.word and fit.both, fit.reason

run = Probe()
parts = [Lst(tuple(map(Int, xs))) for xs in [[2, -3], [-4, 7]]]
left, right = run(program, [(x,) for x in parts])
answer = run(fit.word.body, [(left, right)])[0]
print(fit.actions, answer)
assert answer == Int(17)
PY
```

The original returns 6 and 12. Adding them counts
the constant twice. The learner discovers how to
produce 17 from the partial answers.

Pass [`learn_merges`](../experiments/traced_fragments/reductions.py)
a search vocabulary, a dictionary of names to
expanded program bodies and sequences of integers.
Each program takes a single list and should return
an integer. The new name labels the learned operation
and must be distinct from other actions. Only sequences
of length at least two with integer answers on all
nonempty intervals count toward `min_streams` in
practice and in each panel of `check`.

For every split the two partial answers are the
input and the whole answer is the target. The
learner checks every split of every interval.
That covers all binary trees on the tested
sequences. It provides no guarantee on other data.
A contradiction means those two answers alone are
insufficient. Inspect `reason` on failure, and use
`word` only when present. The `both` flag says
practice witnessed a change in output when either
one of the two arguments varied by itself.
The example uses the ordinary bounded `Probe`. The
timing experiments also use a batched native
executor listed below.

#### Learn to predict continuations

What must a learner remember to update a running
answer? The [predictive state experiment](../hypotheses/traced-learning-predictive-state.md)
asks an existing procedure what it would say if
we appended different suffixes. Run from the
`wandering-light` root.

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - <<'PY'
from experiments.traced_fragments.predictive import identify
from experiments.traced_fragments.predictive_symbols import learn_symbols
from experiments.traced_fragments.words import vocabulary

def answers(rows):
    assert all(-6 <= x <= 6 for row in rows for x in row)
    return [sum(row) ** 2 for row in rows]

small = [0] + [z for i in range(1, 7) for z in (i, -i)]
contexts = [(x,) for x in small]
basis = identify(answers, contexts, [(), *contexts])
print(basis.suffixes)
tables = {"square": basis.responses(answers, small)}
words = [w for w in vocabulary() if w.name in {"add", "sub", "sq", "inc", "dec", "1", "2", "mul"}]
student = learn_symbols(words, small, tables)
new = [12, -23, 7]
machine = basis.compile(new, student.predict(new)["square"])
assert machine and machine.run(new) == (144, 121, 16)
print(machine.run(new))
PY
```

The teacher squares the running sum. We give it
only small numbers. [`identify`](../experiments/traced_fragments/predictive.py)
chooses the empty suffix, then appending 1 and
appending −1. The state predicts those three
answers. [`learn_symbols`](../experiments/traced_fragments/predictive_symbols.py)
finds programs to fill the table on new integers.
The last line prints `(144, 121, 16)`.

* Supply a function answering a batch of sequences
  with integers, marking unavailable responses
  with `None`. Prefixes must be nonempty and the
  first suffix must be empty. A missing answer,
  a zero first column or rank above `limit` gives
  no basis. There is no guarantee outside the
  examples. Test on independent streams.
* For a known finite alphabet, use
  `basis.compile(symbols, basis.responses(answers, symbols))`
  directly. Symbols can be strings or other
  hashable objects. `run` gives the predicted
  answer after each item. A missing symbol or
  nonintegral coordinate fails the sequence.
* When predicting on new integers without teacher
  access, learn from complete response tables.
  More than one table can share a program.
  The first training symbol determines the
  offset. Use `center=False` for exact column
  sharing only. Inspect `student.fits` for the
  programs or reasons for failure. An incomplete
  prediction prevents compiling that machine.

#### Predict the next answer with fewer queries

Use the original procedure on short sequences with a new
symbol, such as 12. The [planner](../experiments/traced_fragments/predictive_queries.py)
uses the dependence between different answers on the
familiar alphabet to decide which questions to ask.
Run from the `wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.traced_fragments.predictive import identify
from experiments.traced_fragments.predictive_queries import plan_queries

def teacher(rows):
    return [sum(row) ** 2 for row in rows]

known = [0, 1, -1, 2, -2]
prefixes = [(x,) for x in known]
basis = identify(teacher, prefixes, [(), *prefixes])
table = basis.responses(teacher, known)
plan = plan_queries(basis, known, table, numeric=True)
assert plan.contexts == (((), ()),)
new = [12, -23, 7]
estimates = plan.responses(teacher, new)
machine = basis.compile(new, estimates)
assert machine.run(new) == (144, 121, 16)
PY
```

Here the selected context has an empty prefix and
suffix. The only question is what the teacher would
answer on the symbol alone. For text, omit `numeric=True`
so the learner cannot use the value of a symbol in its
equations. A plan with no contexts needs no teacher
calls after fitting. A missing response or fractional
reconstruction returns `None`. Even an integer prediction
can be wrong. [Check independent sequences](../hypotheses/traced-learning-predictive-state.md#the-smaller-query-set-transfers-to-numbers-and-text)
before relying on a new table.

#### Find which histories are worth testing

When teacher calls cost more than bookkeeping, start
with [sparse state discovery](../experiments/traced_fragments/predictive_cross.py).
The teacher here counts the letter a and adds one.
The learner discovers that appending a to a behaves
differently from doubling the answer. Run from the
`wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.traced_fragments.predictive_cross import identify_sparse

def teacher(rows):
    return [1 + row.count("a") for row in rows]

basis = identify_sparse(teacher, "bcadefgh", ["", *"abcdefgh"], seed=0)
assert basis.matrix == ((1, 2), (2, 3))
machine = basis.compile("ab", basis.responses(teacher, "ab"))
assert machine.run("aaaba") == (2, 3, 4, 4, 5)
PY
```

The empty continuation always comes first. Each wrong
prediction supplies a row and column to measure.
After random checks pass, the learner pairs histories
and continuations that produced distinct answers.
It can [miss an interaction](../hypotheses/traced-learning-predictive-state.md#tests-between-distinct-behaviors-recover-the-missed-text-rules)
outside the questions it asked. Validate on fresh
sequences and keep the original routine as fallback.
Use `identify` to measure the full starting table.
The resulting `Basis` from either method works with
`plan_queries` above.

#### Check the state before relying on it

The basis stores selected histories, continuations
and answers to their concatenations. Replay this
small grid without asking the teacher again. Here
the teacher advances a counter every fourth symbol.
With an incomplete table, the machine advances at
seven. From the `wandering-light` root run

```bash
uv run python - <<'PY'
from experiments.traced_fragments.predictive import identify
from experiments.traced_fragments.predictive_cross import consistent_coordinates

def teacher(rows):
    return [len(row) // 4 for row in rows]

def fit(lengths, endings):
    p = ["a" * i for i in lengths]
    s = ["a" * j for j in endings]
    basis = identify(teacher, p, s)
    return basis, basis.compile("a", basis.responses(teacher, "a"))

small, early = fit([5, 1, 2, 3], [0, 4, 2, 1])
assert early.run("a" * 7)[-1] == 2
assert not small.reproduced_by(early)
full, fixed = fit(range(1, 6), range(6))
assert fixed.run("a" * 7)[-1] == 1
assert full.reproduced_by(fixed)
assert consistent_coordinates(full, fixed)
PY
```

After `identify_sparse`, apply the check to a
machine compiled on familiar symbols. If it fails,
try `identify` once on the original context pool
and recompile. The [timing comparison](../hypotheses/traced-learning-predictive-state.md#repair-preserves-the-speedup-on-stack-and-text)
favored `basis.reproduced_by(machine)` on stack
for simplicity. On text, `consistent_coordinates(basis, machine)`
was faster. It checks whether running each selected
history gives the entire expected state, and whether
each selected continuation returns the answer its
coordinate predicts. The latter check uses rational
arithmetic. Intermediate fractions can still make
`machine.run` fail. Neither method validates unseen
inputs. Check a separate panel before installing.

#### Share a state across programs

[One state can support multiple answers](../hypotheses/traced-learning-predictive-state.md#several-programs-can-share-one-smaller-state).
In this example each original procedure counts
ordered pairs of distinct positions containing
the specified symbol. Learn the balance between
zeros and ones by answering just the questions
that distinguish the shared states. Run from
the `wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.traced_fragments.predictive import identify
from experiments.traced_fragments.predictive_shared import share

def counter(symbol):
    def query(rows):
        return [row.count(symbol) * (row.count(symbol) - 1) for row in rows]

    contexts = [(0,), (1,), (0, 0), (1, 1)]
    basis = identify(query, contexts, [(), *contexts])
    return basis.compile((0, 1), basis.responses(query, (0, 1)))

joint = share([counter(0), counter(1)], (0, 1), constant=True)
labels = [row.count(0) - row.count(1) for row in joint.histories]
balance = joint.teach(labels)
assert balance.rules is joint.rules
assert joint.run((0, 1, 1)) == ((0, 0), (0, 0), (0, 2))
print(balance.run((0, 1, 1, 1, 0)))
PY
```

The new readout returns `(1, 0, -1, -2, -1)` without
changing a transition. `coordinates` lists the
retained machine and slot indices. Pass
`constant=True` to allow a fixed offset. Any
complete set of integer labels fits the chosen
histories, including inconsistent guesses about
future behavior. Check on fresh sequences.

The reduction is exact for the rational linear
models on the given alphabet. The integer runner
rejects fractional retained coordinates or
outputs. It can still succeed where an original
machine rejects a fractional auxiliary coordinate
that was dropped during sharing.

#### Update an answer after a replacement

[Some learned machines can undo earlier items](../hypotheses/traced-learning-predictive-state.md#some-edits-need-no-history).
This example infers updates from the answers of
an existing procedure and checks whether these
updates have a common start, commute and can be
inverted. Run from the `wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.traced_fragments.predictive import identify
from experiments.traced_fragments.predictive_edits import reversible

def answers(rows):
    return [sum(row) ** 2 for row in rows]

alphabet = [0, 1, -1, 2, -2]
tests = [(x,) for x in alphabet]
basis = identify(answers, tests, [(), *tests])
machine = basis.compile(alphabet, basis.responses(answers, alphabet))
editor = reversible(machine)
assert editor is not None
left = editor.start([2, 0])
right = editor.start([-2, 0])
assert left[0] == right[0] == 4
print(editor.replace(left, 0, 1)[0], editor.replace(right, 0, 1)[0])
PY
```

This prints `9 1`. Keep the returned state for
the next edit. Its first coordinate is the
answer. You must supply the actual old value.
The machine keeps no positions and cannot check
that the value is present. `reversible` returns
`None` if the algebraic test fails. An unavailable
symbol or a nonintegral final state fails the edit.

The certificate concerns the linear model in
rational arithmetic. A separate comparison to
the original procedure still matters. A successful
edit does not check integrality at intermediate
positions of the edited input.

#### Learn a state from changes in an answer

The [edit learner](../experiments/traced_fragments/edit_state.py)
asks an existing function about short sequences.
It keeps the current answer and a state that
tells it how to change the answer after each
new item. Run from the `wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.traced_fragments.edit_state import learn_edits

def teacher(words):
    return [sum(abs(x) for x in word) // 2 for word in words]

machine = learn_edits(teacher, range(-3, 4), [(0, 1), (1, 1), (-2, 1, 3)])
assert machine is not None
print(machine.run((1, -2, 3, 1)))
even = machine.start(0)
odd = machine.start(1)
assert even[0] == odd[0] == 0
print(machine.step(even, 1)[0], machine.step(odd, 1)[0])
PY
```

This prints `(0, 1, 3, 3)` and `0 1`. The
states track the parity lost by the division.
`start` and `step` return the answer and state
index together. Keep both. The machine has
no need for the earlier inputs. `run` collects
the prefix answers for you.

* The callback receives a list of symbol tuples.
  Return integers for arithmetic updates, or
  tuples of hashable items for edits at either
  end. Supply the alphabet and check words.
  A failed check can trigger further questions
  and a new state. `repeat=True` also checks each
  doubled symbol followed by learned suffixes.
* `limit` bounds the states. `max_queries` bounds
  distinct questions per direction. Learning
  returns `None` if an answer is missing or
  neither direction fits within the limits.
  An unseen symbol or an inapplicable deletion
  makes the learned update return `None`.
* Check performance and accuracy on independent
  streams. [Finite tests missed a switch](../hypotheses/traced-learning-changes-of-state.md#a-test-after-repetition-reveals-the-missing-state)
  and a teacher can stop answering on long
  inputs. The time measurements used a separate
  research implementation.

#### Learn shortcuts for a batch of answers

The [shared answers experiment](../experiments/shared_answers.py)
learns from outputs of deterministic functions on the same inputs.
It needs integer or string answers. `None` records a refusal.
One function can supply another by a simple transformation such
as squaring. The planner breaks circular dependencies
by calling as few original functions as possible on the proposed
graph. An edge that fails validation adds a direct call.

From the `wandering-light` root, try this small example.

```bash
uv run python - <<'PY'
from experiments.shared_answers import challenges, learn

def call(j, rows):
    def costly(x):
        v = sum(a * a for a in x)
        return (v, v * v, -v)[j]
    return list(map(costly, rows))

opening = [(2, 3), (3, 4), (1, 2), (-2, 7), (1, -5), (-3, 1)]
checks = challenges([(2,), (-90,), (4, 4), (1, 1, 1)], budget=3)
observed = opening + checks
plan = learn(observed, [call(j, observed) for j in range(3)], screen=4)
assert sum(link is None for _, link in plan.order) == 1
fresh = [(1, 7), (3, -5)]
answers, retries = plan.run(fresh, call)
assert answers == [call(j, fresh) for j in range(3)]
assert retries == 0
print(plan.order)
PY
```

The first `screen` rows propose relationships. The remaining
rows, including challenges, check them before use. Choose a
challenge menu from legal inputs. The selector alternates short
and long lengths and prefers large symbols. During execution,
`call(j, rows)` supplies any missing answers. Use
`allowed=lambda j, y: -(1 << 63) <= y < (1 << 63)` for an
integer-only interface with signed 64-bit limits.

A wrong value can still look valid. Audit on separate inputs,
including changed lengths and values, and compare refusals.
[Timing on Python](../hypotheses/traced-planning-shared-answers.md#systematic-checks-preserve-the-savings-on-longer-jobs)
includes learning and extra checks. The method [failed on
stack](../hypotheses/traced-planning-shared-answers.md#one-learned-check-and-a-reserve-for-novel-failures-work-together-on-python).
It stays separate from the solver.

#### Learn from prefix answers already requested

When a caller already needs every intermediate
answer, [learn an update](../experiments/traced_fragments/prefix_updates.py)
from those replies. Here a previous call
returned the running sum of absolute values
on each of two streams. Run from the
`wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.traced_fragments.prefix_updates import PrefixPlan

def ask(rows):
    return [sum(abs(x) for x in row) for row in rows]

plan = PrefixPlan(range(-3, 4), [(-2, 1, -2), (1, 0)], seed=7)
rule = plan.learn([2, 3, 5, 1, 1], ask)
assert rule is not None
assert rule.run((2, -1, 3)) == (2, 3, 6)
cursor = rule.step(rule.start(-2), 1)
assert cursor[0] == 3
assert rule.step(cursor, 4) is None
PY
```

* Flatten the replies in stream order, then by
  increasing prefix length. Leave out the empty
  prefix. The learner tries selecting a symbol
  by maximum, minimum, first or last position,
  then adding an integer contribution or
  concatenating tuples at either end. It tests
  the first consistent proposal.
* The callback receives a list of input tuples.
  Return one final integer or tuple per input.
  The plan asks about missing individual items,
  then pairs with different contributions when
  possible and [a long reversal](../hypotheses/traced-learning-changes-of-state.md#a-short-test-and-a-long-reversal-caught-the-false-updates).
  Reuse a plan across teachers on the same
  histories. Use a small alphabet of ordered,
  hashable symbols. Stored preferences take quadratic
  space in its size.
* Use the original function when learning
  returns `None`, a teacher declines a query or
  a new item is outside the alphabet. A finite
  check can still accept a wrong rule, as happened
  on [new histories and restricted alphabets](../hypotheses/traced-merging-updates.md#matching-local-operations-is-insufficient-on-mixed-inputs).
  Validate on fresh inputs and lengths. Where mistakes
  are unacceptable, keep checking the original.
  The learner computes only the final
  answer on probes. Pass a list or tuple
  to `run` for a batch of prefix answers.
  Iterators and the `step` API consume one
  item at a time. See the [batch checks](../hypotheses/traced-learning-changes-of-state.md#batch-serving-preserved-the-decisions-and-the-refusals)
  and [whole-job timings](../hypotheses/traced-learning-changes-of-state.md#learning-still-pays-after-batching-but-the-incremental-gain-varies).

#### Merge rules from disjoint input sets

A teacher might always give zero on
negative inputs. Several rules predict that
constant. The [merge](../experiments/traced_fragments/merge_updates.py)
keeps every equivalent interpretation until
it can consult the rule on positive inputs.

```python
from experiments.traced_fragments.merge_updates import merge_updates
from experiments.traced_fragments.prefix_updates import PrefixPlan


def answer(rows):
    return [max(0, h[-1]) for h in rows]


left = PrefixPlan([-2, -1], [(-2, -1, -2)]).learn([0, 0, 0], answer)
right = PrefixPlan([1, 2], [(1, 2, 1)]).learn([1, 2, 1], answer)
assert left.operation == "input/max"
assert right.operation == "last"
joined = merge_updates(left, right, answer, seed=42)
assert joined.run((1, -2, 2, -1)) == (1, 0, 2, 0)
assert joined.run((1, 3)) is None
```

Use nonempty, disjoint sets with a common
ordering. Both sides must return integers,
or both must return tuples. If the old rules
allow incompatible answers on mixed streams,
the merge returns `None` without asking.
Otherwise it checks short pairs across the
boundary and long runs in reverse order.
Keep the original rules for use on refusal.
A successful merge preserves all local
outputs. Agreement with the teacher on
new mixtures is [only empirically tested](../hypotheses/traced-merging-updates.md#equivalent-local-rules-recover-every-correct-joint-rule-on-this-panel).

#### Extend the machine to new integers

If both inputs and answers are integers, learn
on a small symmetric interval. Then look for
changes that repeat as the input increases.
This example jumps straight from the interval
to requested integers. Run from the
`wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.traced_fragments.edit_state import learn_edits
from experiments.traced_fragments.integer_cycles import extend_integers

def teacher(words):
    return [sum(map(abs, word)) // 2 for word in words]

small = learn_edits(teacher, range(-6, 7), [(1, 1)], repeat=True)
assert small is not None
extended = extend_integers(small, [-73, 80])
assert extended is not None
print(extended.run((-73, 1, 80)))
PY
```

This prints `(36, 37, 77)`. The extension
makes no teacher calls. For every state, it
models the change in the emitted value and
the destination as the integer varies. One
period adds the same amount to the value and
brings back the same destination. The learner
tries one cycle across zero and then separate
patterns for each sign. If neither fits it
returns `None`. Use independent checks.
[A temporary plateau](../hypotheses/traced-programming-state-transitions.md#longer-confirmation-loses-correct-programs)
can fool the learner.

#### Learn shared functions from final answers

The [choice learner](../experiments/shared_choices.py)
knows how the calls connect. Each function has
a small set of possible implementations. The
only feedback is the answer of a whole program.
Run this from the `wandering-light` root.

```bash
uv run python - <<'PY'
from operator import neg
from experiments.shared_choices import Call, Choices

def up(x):
    return x + 1

def down(x):
    return x - 1

def double(x):
    return 2 * x

learner = Choices({
    "shared": [down, up, neg],
    "left": [down, up, double],
    "right": [down, up, double],
})
learner.observe(Call("left", Call("shared", 1)), 0)
assert learner.options("shared") == {down, neg}
assert learner.options("left") == {double, up}

learner.observe(Call("right", Call("shared", 4)), 6)
code = learner.resolved()
assert code == {"shared": down, "left": double, "right": double}
print(code["left"](code["shared"](10)))
PY
```

The first answer fits either decrement then
double, or negate then increment. The second
answer alone also has two explanations, but
only decrement is possible in both. Settling
the shared function settles the earlier caller.
The returned functions can run directly.

Use deterministic functions, hashable values
and a fixed set of consistent answers. A
candidate can return `NotImplemented` to
reject an input. `observe` returns the number
of attempted calls and accepts a keyword
`limit` on that work. It cannot interrupt a
single slow function. A detected contradiction
raises `ValueError`. Exceeding the limit raises
`TimeoutError`. Neither changes the choices.
Propagation can leave alternatives that cannot
all coexist, especially for repeated names.
[How forgetting works](../hypotheses/traced-learning-shared-choices.md#forget-callers-that-admit-all-remaining-choices).

#### Learn a planner before identifying the calls

The [symbolic planner](../experiments/traced_fragments/symbolic.py)
learns when to call anonymous functions and which
combinations recur. The caller supplies argument
types and postfix paths. A nonnegative integer
is a shared name. Negative integers copy inputs
starting from the top at `-1`. Names remain stable
across training tasks. Each `behaviour` key must
identify a different example for library induction.

From the `wandering-light` root, fit on anonymous
paths, try a wrong binding, then revise it using
the same learned policy. This example supplies
the assignments. For a learner that infers them
from tests, see [noisy Python tests](#learn-functions-from-noisy-python-tests).

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- uv run python - <<'PY'
from types import SimpleNamespace
from experiments.traced_fragments import symbolic
from experiments.traced_fragments.words import vocabulary
from wandering_light.stack_machine import parse_stack
from wandering_light.stack_pbe import BASIS, run_program

def practice():
    for i in range(1, 8):
        task = SimpleNamespace(behaviour=i, inputs=(str(i),), outputs=(str((i+1)**2),))
        yield task, [-1, 2, 0]

plan = symbolic.fit(practice(), {2: "i", 0: "i"}, slots=4, bits=3, correct=True)
planner = plan.prepare()
by_name = {w.name: w for w in vocabulary()}
menu = [by_name[k] for k in ["sq", "inc", "dec", "len"]]
for op in (2, 1):
    bound = planner.bind(menu, {2: op, 0: 0})
    result, _ = run_program(bound.words[-1].body, parse_stack("4", basis=BASIS))
    print(result)
PY
```

The learned composite changes from `(4−1)² = 9`
to `(4+1)² = 25`. In search use
`Solver(bound.words, ...)` and supply
`costs=bound(inputs, outputs)` to `solve`. Call
`planner.priorities(inputs, outputs)` for estimated
use by name, including dependent templates.
Partial bindings retain the ordinary operations
and only compile templates with all names known.

When tests leave several plausible answers, use
`planner.bind_candidates(menu, candidates)`. Map
each observed name to its leading word indices.
A single index enables templates. A tie divides
that name's predicted use equally among the
leaders. An omitted name with a known signature
shares among all compatible words. Include
aliases if they pass the tests. In the example
above, try the following after preparing the menu.

```python
tied = planner.bind_candidates(menu, {0: [0], 2: [1, 2]})
assert tied.words == menu
prices = tied(("4",), ("25",))
assert len(prices) == len(menu)
```

From a [demand learner](#learn-the-functions-a-request-is-likely-to-use)
whose callables carry a word index `i`, use
`{k: [f.i for f in fs] for k, fs in learner.leaders.items()}`.
This includes tentative guesses. Use `learner.functions`
for permanent choices. See [the comparison with
using only confirmed names](../hypotheses/learning-to-use-uncertain-functions.md#even-a-tied-vote-improves-stack-synthesis).

Omit `bits` for full precision. Use `bits=4` alone
for simple rounding. With `bits=3, correct=True`,
the [packer](../experiments/compact_prices.py)
uses training features to compensate for each
rounding error. Keep `plan` for storage. Call
`prepare()` once to unpack it. The [storage
comparison](../hypotheses/learning-a-plan-before-its-functions.md#three-bits-per-weight-save-a-third-of-the-compressed-archive)
also compresses the serialized data with zlib.

#### Learn functions from noisy Python tests

Use [`infer`](../experiments/function_tests.py)
when callers can disagree. Each test gets a
`call` function and returns a Boolean. It
can branch or loop. Run from the
`wandering-light` root.

```bash
uv run python - <<'PY'
from operator import neg
from experiments.function_tests import infer

def up(x):
    return x + 1

def down(x):
    return x - 1

tests = [
    lambda call: call("f", 2) == 3,
    lambda call: call("f", 5) == 6,
    lambda call: call("f", 5) == 4,
    lambda call: call("g", call("f", 4)) == -5,
]
menus = {"f": [down, up], "g": [up, neg]}
result = infer(menus, tests)
assert result.stable
assert result.functions == {"f": up, "g": neg}
print(result.functions["g"](result.functions["f"](10)))
PY
```

Initially neither choice for `g` passes its
test. Changing `f` makes the next pass
informative. Each pass measures changes in
the number of tests passed, holding the
other choices fixed. It applies all strict
improvements together, retaining a guess
on a tie. If several alternatives improve
equally, the first wins. The menus also
supply the initial guesses.

Use pure functions, terminating tests and
hashable arguments. Equal arguments must be
interchangeable. A candidate can return
`NotImplemented` to fail that test execution.
Let errors from `call` propagate. Only tests
that could be affected are revisited. This
includes names read on an alternative branch.
`result.applications` counts uncached calls.
The default `passes=8` is a limit. Changes
can interfere or cycle. Check `result.stable`
for convergence. Even stable answers can be
wrong. Unpaired names without evidence
keep their first guess. Prefer [hard constraints](#learn-shared-functions-from-final-answers)
when every example is correct and you want
only unambiguous answers.

To [let evidence decide whether to share](../hypotheses/learning-shared-functions-from-tests.md#reuse-breaks-ties-across-domains),
give `infer` disjoint pairs of names. Each
pair updates together. With the default
`split_cost=0.5`, any extra passing test is
worth specializing for. Among equal test
counts the shared choice wins. A cost of 1
charges a full test per split. If one test
can read both names, the learner may need
to try every combination of their candidates.
Unpaired names still update individually.

```bash
uv run python - <<'PY'
from experiments.function_tests import infer

def up(x):
    return x + 1

def down(x):
    return x - 1

menus = {"old": [down, up], "new": [down, up]}
checks = [lambda call: call("old", 4) == 5]
pair = [("old", "new")]
assert infer(menus, checks, pairs=pair).functions == {"old": up, "new": up}
checks.append(lambda call: call("new", 4) == 3)
assert infer(menus, checks, pairs=pair).functions == {"old": up, "new": down}
PY
```

For a stream, keep the same menus and add
one batch at a time. With `replay=0` the
learner keeps each choice and its lead over
the best alternative on discarded tests.
A later batch can overturn that lead. It is
an estimate, since changing other functions
can invalidate the evidence.

```bash
uv run python - <<'PY'
from operator import neg
from experiments.function_tests import FunctionLearner

def up(x):
    return x + 1

learner = FunctionLearner({"f": [neg, up], "g": [neg, up]}, replay=1)
learner.update([lambda call: call("f", 0) > 0 and call("g", 1) == 2])
result = learner.update([lambda call: call("g", 0) == 1])
assert result.functions == {"f": up, "g": up}
PY
```

The first test depends on `g` only while
trying a replacement for `f`. Replaying it
after a separate test teaches `g` lets the
learner discover `f`. It keeps up to
`replay` tests in `learner.retained`. The
priority adds 1 / (1 + lead) over distinct
names with alternatives, including those
read on alternate branches. Ties use a
fixed seed by default. Keep closures small
so retaining a test does not retain an
entire batch. The returned snapshot gives
the work for the latest update, including
any final pass to refresh the leads.

#### Learn the functions a request is likely to use

When a library of tests is available and
only a few calls are affordable, try
[`DemandLearner`](../experiments/function_tests.py).
Each test declares the names it can call.
List repeated calls too, since the learner
estimates the cost of a test from its length
and the number of implementations to try.
Pass a mapping of names to expected use,
for example `planner.priorities(inputs, outputs)`
from [the symbolic planner](#learn-a-planner-before-identifying-the-calls).
Run from the `wandering-light` root.

```bash
uv run python - <<'PY'
from operator import neg
from experiments.function_tests import DemandLearner

def up(x):
    return x + 1

menus = {k: [neg, up] for k in ("a", "b", "c")}
tests = [
    (("c",), lambda call: call("c", 3) == -3),
    (("a", "b"), lambda call: call("b", call("a", 2)) == -3),
    (("a",), lambda call: call("a", 0) == 1),
]
learner = DemandLearner(menus, tests)
assert learner.update({"a": 0.3, "b": 0.7}, budget=5) == 5
assert learner.functions == {"a": up, "b": neg}
assert learner.update({"c": 1.0}, budget=3) == 2
assert learner.functions["c"] is neg and learner.remaining == 1
PY
```

A test is available once it has only one
unknown name. Here the test of `a` unlocks
the test of `b`. The latter runs `a` once,
reusing its result across both choices for
`b`. Each update favors expected use per
estimated call. Missing priorities are zero.
Ties favor earlier tests. Menus with one
choice are free. The same purity, error and
hashability rules apply as for [noisy function
tests](#learn-functions-from-noisy-python-tests).

The return value counts actual applications
during the update. Unspent calls carry over.
A test cut short by the budget gives no
votes and is discarded. By default a unique
leader in cumulative tests passed becomes
permanent, even if wrong. Cycles of unknown
calls can remain unresolved. Use `infer` to reconsider
earlier choices when more work is available.

For noisy tests with several chances to
check a name, pass `confirm=True`. A name
then needs a unique leader that passed at
least two tests. After the first vote the
learner prices and tries the leaders first.
If none passes, it tests the rest with the
same cache. A single passing test leaves a
name open even if no further test is ready.
For example, add a second test of `a` to
the example above and start a new learner.

```python
more = tests + [(("a",), lambda call: call("a", 1) == 2)]
careful = DemandLearner(menus, more, confirm=True)
assert careful.update({"a": 1}, budget=2) == 2
assert "a" not in careful.functions
assert careful.update({"a": 1}, budget=1) == 1
assert careful.functions == {"a": up}
```

[Confirmation helped masked stack search](../hypotheses/learning-what-to-ask-once.md#confirming-guessed-functions-improves-search-on-the-stack).
For [sparser Python tests](../hypotheses/learning-what-to-ask-once.md#confirmation-costs-too-much-coverage-in-python)
keep the default.

#### Learn from unordered call profiles

Use [`Choices.observe_profile`](../experiments/shared_choices.py)
when a demonstration records which functions
ran but omits how the program connected
them. Pass one `(name, arity)` per call,
including repeats. Run this example from
the `wandering-light` root.

```bash
uv run python - <<'PY'
from experiments.shared_choices import Choices

def up(x):
    return x + 1

def down(x):
    return x - 1

learner = Choices({"a": [up, down], "b": [up, down]})
learner.observe_profile([("a", 1), ("b", 1)], [5], 5)
assert not learner.resolved()

learner.observe_profile([("a", 1), ("a", 1)], [5], 7)
assert learner.resolved() == {"a": up, "b": down}
PY
```

The first example requires opposite shifts
in either order. The second requires two
increments. This identifies both functions.
The learner does not have to know which ran
first.

Use short profiles. Each possible tree uses
every call exactly once, with any external
input readable repeatedly. Each observation
can have its own tree. Every candidate for a
name needs to accept the stated arity. The
same rules for `NotImplemented`, `limit` and
consistency apply here. The limit counts
candidate executions. Assigning calls to
subtrees can itself take exponential work.
See [what transfers from call counts](../hypotheses/traced-learning-from-call-counts.md).

#### Learn when only invocation counts are available

If a profiler records only how often each name
appeared, supply arities for your candidate
functions. The observation can omit even the
number of arguments that each call used.

Run this example from the `wandering-light` root.

```bash
uv run python - <<'PY'
from operator import mul
from experiments.shared_choices import Choices

def step(x):
    return x + 1

arities = {step: 1, mul: 2}
learner = Choices({"a": arities, "b": arities})
learner.observe_counts({"a": 1, "b": 1}, [3], 10, arities=arities)
assert not learner.resolved()
learner.observe_counts({"a": 2}, [3], 5, arities=arities)
assert learner.resolved() == {"a": step, "b": mul}
PY
```

The result 10 is explained by adding one to
the square of 3. Either name could be the
multiplication. Calling `a` twice on 3 to
get 5 identifies it as the increment, which
also resolves `b` in the first observation.

Use positive integer counts and nonnegative
integer arities. The same restrictions as
[profiles](#learn-from-unordered-call-profiles)
apply. In particular, a timeout discards the
entire observation. [Expensive early lessons](../hypotheses/traced-learning-from-call-counts.md#an-expensive-lesson-can-lower-total-work)
can reduce work later on.

#### Choose a lesson from current knowledge

Use `lesson_order` with the current candidate
sets. It yields an index, then checks for
changes before choosing again. In this
example the last lesson identifies `a`.
The first then identifies `b`, so the learner
can skip the middle one. Run from the
`wandering-light` root.

```bash
uv run python - <<'PY'
from operator import mul
from experiments.shared_choices import Choices, lesson_order

def step(x):
    return x + 1

arities = {step: 1, mul: 2}
learner = Choices({"a": arities, "b": arities})
profiles = [{"a": 1, "b": 1}, {"b": 2}, {"a": 1}]
answers = [10, 27, 4]
used = []
for j in lesson_order(profiles, learner.options):
    learner.observe_counts(profiles[j], [3], answers[j], arities=arities)
    used.append(j)
assert used == [2, 0]
assert learner.resolved() == {"a": step, "b": mul}
PY
```

The score multiplies the possible call orders
by the number of candidate assignments, counting
each occurrence separately. Smaller comes first.
With varying numbers of inputs, pass
`input_counts=[len(xs) for xs in inputs]` and
`max_arity=max(arities.values())`. This weights
each profile by the possible choices of inputs
at the leaves. With binary calls, a two-call
tree can read up to three inputs. Doubling
the width multiplies this estimate by eight.
See [the effect on early learning](../hypotheses/traced-where-to-spend-the-first-compute.md#fewer-possible-inputs-make-better-early-lessons).

Ties follow the input order. Use consistent
observations since skipped lessons cannot
detect contradictions. See [the comparison on
two machines](../hypotheses/traced-where-to-spend-the-first-compute.md#the-fewest-remaining-combinations-first).

#### Identify operations from batch totals

A profiler can record how many times each
function ran and count the primitive operations
across the whole batch. If a function always
executes the same operations, some batches
can tell you exactly what a call contains.
In this example both functions always run
in the same batch.

```bash
uv run python - <<'PY'
from experiments.call_counts import recover_counts

observed = [
    ({"a": 2, "b": 1}, {"add": 3, "reverse": 1}),
    ({"a": 1, "b": 2}, {"add": 3, "reverse": 2}),
]
assert recover_counts(observed) == {
    "a": {"add": 1},
    "b": {"add": 1, "reverse": 1},
}
PY
```

Each pair gives function counts followed by
operation counts. Missing entries are zero.
Every operation must belong to a counted call.
Use `nonempty=False` if a call can do no work.
The learner tightens integer bounds and returns
only completely determined contents. It can
miss deductions. This assumes reliable totals
and excludes functions whose costs change with
the inputs. An operation like a loop can count
as one call even when the work inside varies.

[The next step](../hypotheses/traced-learning-inside-new-functions.md#whole-answers-identify-the-code-inside-a-new-function)
uses answers to whole programs to infer the
order and arguments of these operations.

#### Resume the traced learning experiments

The [future work list](STATUS.md#future-work) links the predictions
and decision criteria. On UltraDesk, the local evidence directory is
`checkpoints/learning-value-20261221/` in the main checkout. Start in
a separate worktree. The saved shell scripts embed the original worktree
path, so reuse the standard worktree location named `learning-value-dec21`
or update paths in a private copy first. Source folds are in `folds.json`.
The cached comparison is in `it-pool.json`, earlier timings in
`sn-paid.json` and the complete dev cost comparison in `mb-final.json`.
The frozen inverse menu from all eligible training data is `iut.json`.

For the current comparisons, start with the result files
below. These paths are relative to the evidence directory.
Read the hypothesis record for the version of the learner
and the budget rule. Use the commands above for new jobs.
Private drivers sometimes import an older native interface
or use a specific snapshot of the stream runner. The
`commit` on each run identifies the checkout to inspect
for a historical replay.

| Question | Result files | Driver under `launch/` |
|---|---|---|
| [Shorter training on dev](../hypotheses/traced-counterexample-teacher.md#reinvesting-practice-savings-on-traced-dev) | `sdv50-read.json`, `sdv1000-read.json`, price controls `sdp50-read.json`, `sdp1000-read.json` | `stagedev.py`, `sdp.py` |
| [Reusing a fit](../hypotheses/traced-counterexample-teacher.md#how-long-do-the-training-savings-help) | `sfr10-reuse.json`, `sfr50-reuse.json`, `sfr1000-reuse.json` | `stage_reuse.py` |
| [Learning without grades](../hypotheses/traced-practice-horizon.md#functions-help-a-learner-trained-from-requests-alone-on-dev) | `arr-verified.json` on training folds, `ard-verified.json` on dev | `arrive.py`, `arrdev.py` |
| [When to enable functions](../hypotheses/traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems) | `tt-verified.json` | `whenfunctions.py` |
| [Learning while serving](../hypotheses/traced-learning-during-service.md#continued-learning-beats-a-longer-frozen-search) | `wcost-proof.json`, `wmx-diagnostic.json`, `wrt-diagnostic.json` | `matching-freeze-wcost.sh`, `components-of-change-wmx.sh`, `adding-functions-wrt.sh` |
| [Composition beyond replay](../hypotheses/traced-practice-horizon.md#a-gain-remains-beyond-direct-reuse) | `ttreuse-effects.json`, `ardreuse-effects.json` | `ttreuse.py`, `ardreuse.py` |
| [Size of an invention](../hypotheses/traced-inventing-small-functions.md) | `twig-verified.json`, `bind-results.json`, `layer-verified.json` | `twigtest.py`, `bindtree.py`, `layertest.py` |
| [Which calls to allow](../hypotheses/traced-calling-learned-functions.md) | `edge-verified.json` | `edgetest.py` |
| [Retiring unused functions](../hypotheses/traced-retiring-functions.md) | `ret-verified.json` | `retdriver.py` |
| [Smaller candidate table on dev](../hypotheses/traced-inventing-small-functions.md#capacity-saves-memory-on-dev-but-the-accuracy-test-is-inconclusive) | `smd-verified.json` | `smdgrid.py`, `smdverify.py` |
| [Paying for feedback](../hypotheses/traced-practice-horizon.md#more-search-narrows-the-gap-but-does-not-establish-a-match) | `chp-verified.json` | `champ.py` |
| [Which submissions teach useful functions](../hypotheses/traced-learning-from-mistakes.md) | `mf-results.json` | `mistakefit.py`, `mfgrid.py` |
| [Choosing between answers](../hypotheses/traced-agreement-across-searches.md#even-a-good-judge-would-struggle-to-buy-half-a-point) | `alt-headroom.json`, `alt-selection.json` | `affordable_choice.py`, `choose_first.py` |
| [Conditional counts on two machines](../hypotheses/traced-counting-similar-requests.md) | `cx-results.json`, `cxt-pooled.json` | `cxtest.py`, `ctxtr.py` |
| [Building functions from functions](../hypotheses/traced-inventing-small-functions.md) | `des-results.json`, `family-results.json`, `family-matches.json` | `descstudy.py`, `desc_replay.py`, `family_tree.py`, `family_match.py` |
| [Retrieving whole programs](../hypotheses/traced-episodic-memory.md#memory-finds-old-answers-but-struggles-to-tell-when-they-apply) | `mm.json`, `ma-results.json` | `menu_ceiling.py`, `near_answers.py` |
| [Returning to unanswered requests](../hypotheses/traced-unfinished-requests.md) | `ub-results.json`, `ua-results.json` | `unfinished.py`, `arrival_retry.py` |
| [Public command reproduction](../hypotheses/traced-practice-horizon.md#guide-commands-reproduce-the-short-dev-results) | `pub-verified.json` | `pubcheck.py` |
| [Retries without relatives and on typed lists](../hypotheses/traced-unfinished-requests.md#transfer-survives-removing-relatives-the-scheduling-win-does-not) | `uq-results.json`, `ut-results.json` | `unique_retry.py`, `utgrid.py`, `utcheck.py` |
| [Retry timing and alternative prices](../hypotheses/traced-unfinished-requests.md#waiting-two-updates-retains-most-of-the-improvement) | `aging-ub-results.json`, `aging-uq-results.json`, `uc-results.json`, `uh-results.json` | `age_curve.py`, `price_change.py`, `later_calls.py` |
| [Teaching with delayed answers](../hypotheses/traced-unfinished-requests.md#the-middle-first-pass-is-worth-checking-at-equal-cost) | `uf-results.json`, `ur-results.json`, `us-results.json` | `ufgrid.py`, `urgrid.py`, `usgrid.py`, `follow_misses.py`, `limited_delay.py` |
| [Retaining evaluations across a change of policy](../hypotheses/traced-unfinished-requests.md#updating-the-retry-policy-beats-working-longer-with-the-old-one) | `ux-results.json`, `uy-results.json`, `uz-results.json`, `uz-command-tests.log` | `uwbench.py`, `uxgrid.py`, `uxcheck.py`, `uygrid.py`, `uycheck.py`, `balanced_work.py`, `uzgrid.py`, `uzcheck.py` |
| [Learning to reconsider earlier answers](../hypotheses/traced-agreement-across-searches.md#the-learner-can-also-correct-its-own-earlier-answers) | `jos-results.json`, `jos-examples.json`, `jrr-early-results.json`, `jrr-extend-results.json` | `jos.py`, `joswitness.py`, `review_work.py`, `jrgrid.py`, `jrcheck.py` |
| [Using revisions as lessons](../hypotheses/traced-learning-from-corrections.md#self-correction-on-past-questions-fails-to-improve-future-lessons) | `jrf-results.json` | `jfgrid.py` |
| [Bounding time and memory while learning](../hypotheses/traced-unfinished-requests.md#retaining-the-question-is-sometimes-enough) | `bq-results.json`, `bcq-results.json`, `cqpub-results.json` | `bounded_queue.py`, `bqgrid.py`, `bqcheck.py`, `bcqentry.py`, `bcqgrid.py`, `bcqcheck.py`, `cqpubgrid.py`, `cqpubcheck.py` |
| [Choosing which requests wait](../hypotheses/traced-unfinished-requests.md#earlier-requests-benefit-most-from-waiting) and [live typed search](../hypotheses/traced-unfinished-requests.md#sharing-the-faster-queue-with-the-control-changes-the-conclusion) | `tlp-results.json`, `tql-results.json`, `tll-results.json` | `tlp.py`, `tqlive.py`, `tlgrid.py`, `tlcheck.py`, `tqlight.py`, `tllgrid.py`, `tllcheck.py` |
| [Time in short sequences](../hypotheses/traced-optimizing-inventions.md#straight-line-calls-account-for-little-of-the-job) | `opq-profile.json` | `opqgrid.py`, `opqentry.py` |
| [Transfer and matched practice](../hypotheses/traced-remembering-skills.md) | `bt-results.json`, `bg-results.json`, `bd-results.json` | `backward_transfer.py`, `btmix.py`, `balanced.py` |
| [Combining independent learners](../hypotheses/traced-merging-skills.md) | `bm-results.json`, `bx-results.json`, `br-results.json`, `bs-results.json`, `bpub-verified.json` | `merge_skills.py`, `bmgrid.py`, `short_exchange.py`, `brgrid.py`, `share_counts.py`, `bsgrid.py`, `public_merge.py` |
| [When errors teach useful operations](../hypotheses/traced-learning-from-mistakes.md) | `mp-results.json`, `ff-results.json`, `fh-results.json`, `ft-results.json`, `fu-results.json`, `fv-results.json` | `mpgrid.py`, `falsified.py`, `fffit.py`, `ffgrid.py`, `fhfit.py`, `fhgrid.py`, `ftlive.py`, `ftcheck.py`, `fugrid.py`, `fvgrid.py`, `fvcheck.py` |
| [Deciding whether to submit an answer](../hypotheses/traced-agreement-across-searches.md#can-the-same-knowledge-reduce-errors-without-giving-up-the-solve-gain) | `rk-results.json`, `ri-results.json`, `rj-results.json`, `rvd-results.json` | `trust_filter.py`, `risk_sweep.py`, `trust_paid.py`, `rjgrid.py`, `trust_dev.py`, `rvdgrid2.py` |
| [When the partners exchange knowledge](../hypotheses/traced-merging-skills.md#early-sharing-helps-with-current-requests) | `bh-paid.json`, `bh-results.json`, `bi-paid.json`, `bi-results.json` | `bhlive.py`, `bhgrid.py`, `bhcheck.py`, `bilive.py`, `bigrid.py`, `bicheck.py` |
| [Charging for context](../hypotheses/traced-expression-grammar.md#one-bit-is-cheap-and-adds-little-on-tune) and [monitoring search](../hypotheses/traced-compute-allocation.md#visible-progress-did-not-identify-profitable-continuations) | `pm-results.json`, `pg-results.json` | `pmfit.py`, `priorities.py`, `pmgrid.py`, `monitor.py`, `pgcore.py`, `pggrid.py` |
| [Sizes, compression and shared symbols](../hypotheses/traced-compressing-requests.md) | `zcx-stack.json`, `zcx-typed.json`, `zwd-stack.json`, `zwd-typed.json` | `zcx.py`, `zcxlive.py`, `zcxgrid.py`, `zcxtyped.py`, `zcxtest.py`, `zctgrid.py`, `zctverify.py`, `zw.py`, `zwgrid.py`, `zwtgrid.py`, `zwtcheck.py` |
| [Reusing a previous answer on the same inputs](../hypotheses/traced-reusing-answers.md) | `ghv-results.json`, `ghd-results.json` | `ghserve.py`, `ghvgrid.py`, `ghvcheck.py`, `ghd.py` |
| [Replacing unused operations](../hypotheses/traced-retiring-functions.md#every-lost-answer-used-a-removed-action) | `swap-tune.json`, `swd-results.json` | `swapping.py`, `swaputil.py`, `swaptune.py`, `swd.py` |
| [Lazy evaluation of individual cells](../hypotheses/traced-refining-examples.md#demand-saves-calls-coarse-equality-loses-answers) and [shared values](../hypotheses/traced-selective-reuse.md#shared-value-identities-recover-calls-more-easily-than-time) | `ond-tune.json`, `chs-tune.json` | `ondentry.py`, `ondgrid.py`, `ond-src/`, `chsentry.py`, `chsgrid.py`, `chs-src/` |
| [Predicting intermediate computations](../hypotheses/traced-predicting-intermediates.md) | `lmx-results.json`, `lms-results.json`, `lmp-reference.json`, `lmp-results.json`, `lml-tune.json` | `lmx.py`, `lms.py`, `lmpslow.py`, `lmp.py`, `lmpbatch.py`, `lmlfit.py`, `lmlive.py`, `lmlgrid.py` |
| [Teaching functions through examples](../hypotheses/traced-teaching-by-example.md) | `xfs-diagnostic.json`, `xft-tune.json`, `xfu-results.json`, `xfv-tune.json`, `xmg-results.json` | `xfs.py`, `xftfit.py`, `xftverify.py`, `xftgrid.py`, `xfugrid.py`, `xfvgrid.py`, `xmg.py` |
| [Teaching with shared search](../hypotheses/traced-teaching-by-example.md#shared-search-saves-cpu-but-teaches-at-the-same-pace) and transferring to fewer operations | `xmu-results.json`, `xbc-tune.json`, `xbd-results.json` | `xmufit.py`, `xmugrid.py`, `multicall.py`, `multi-src/`, `xbcfit.py`, `xbcverify.py`, `xbdgrid.py` |
| [Practice depth from submission rates](../hypotheses/traced-practice-horizon.md#the-savings-were-real-but-the-shorter-practice-lost) | `cpr-tune.json`, `cph-results.json` | `cprlearn.py`, `cprgrid.py`, `cphgrid.py` |
| [Earlier lessons and their removal](../hypotheses/traced-teaching-by-example.md#some-lessons-depend-on-the-earlier-function) | `xbe-tune.json`, `xbj-results.json`, `xbk-results.json`, `xbl-results.json` | `xbefit.py`, `xbegrid.py`, `xbj.py`, `xbk.py`, `xbl.py` |
| [Choosing a check for an answer](../hypotheses/traced-asking-for-feedback.md) | `qax-check.json`, `qal-audit.json`, `qal-tune.json`, `qam-results.json` | `qax.py`, `qalone.py`, `qaverify.py`, `qalresume.py`, `qamcore.py`, `qam.py` |
| [A question after each proposal](../hypotheses/traced-asking-for-feedback.md#a-small-allowance-for-questions-improves-the-current-service) | `qan-plan.json`, `qan-audit.json` | `qanone.py`, `qangrid.py`, `qanverify.py` |
| [Recovering missing arguments](../hypotheses/traced-learning-arguments.md) | `hpx-discovery.json`, `hpy-offers.json`, `hpy-grade.json` | `hpx.py`, `hpy.py`, `hpycheck.py` |
| [Learning after asking](../hypotheses/traced-asking-for-feedback.md#learning-still-gains-when-every-order-costs-less) | `qap-plan.json`, `qap-audit.json`, `qaq-plan.json`, `qaq-audit.json` | `qapone.py`, `qapgrid.py`, `qapverify.py`, `qaqgrid.py`, `qaqverify.py` |
| [Making practice problems](../hypotheses/traced-practising-from-scratch.md) | `ipt-tune.json`, `ipw-tune.json` | `iptlearn.py`, `iptgrid.py`, `iptverify.py`, `ipwlearn.py`, `ipwgrid.py`, `ipwverify.py` |
| [Different uses of a function library](../hypotheses/traced-diverse-inventions.md) | `dvi-tune.json`, `dvf-results.json` | `dvigrid.py`, `dvfgrid.py` |
| [Same behavior, different code](../hypotheses/traced-same-function.md) | `als-results.json`, `alf-tune.json` | `alsdiag.py`, `lmpbatch.py`, `alfgrid.py` |
| [Learning which steps to try while learning functions](../hypotheses/traced-teaching-by-example.md#more-inventions-recovered-with-every-new-teacher) | `xbp-tune.json`, `xbr-results.json`, `xbr-check.json` | `xbpfit.py`, `xbpgrid.py`, `xbrfit.py`, `xbrgrid.py`, `xbrcheck.py` |
| [Serial learning from examples](../hypotheses/traced-teaching-by-example.md#the-ordinary-solver-learns-the-same-functions-and-saves-work) | `xbs-results.json` | `xbsone.py`, `xbsgrid.py` |
| [Learning to update an answer](../hypotheses/traced-learning-updates.md#choosing-by-cost-preserves-answers-and-pays-for-discovery) | `ufx-results.json`, `ufc-results.json`, `ufg-results.json`, `ufg-check.json` | `ufx.py`, `ufcgrid.py`, `ufcjob.py`, `ufggrid.py`, `ufgjob.py`, `ufgcheck.py` |
| [Reusing an update and finding hidden state](../hypotheses/traced-learning-updates.md#changing-what-the-learner-remembers) | `ufp-offers.json`, `ufp-grade.json`, `ufm-results.json`, `ufm-checked.json` | `ufp.py`, `ufpcheck.py`, `ufm.py`, `ufmcheck.py` |
| [Choosing which compositions to keep](../hypotheses/traced-learning-redundant-compositions.md#different-filters-offer-little-beyond-one-global-profile) | `cra-results.json` | `cra2.py` |
| [Competing with earlier solutions](../hypotheses/traced-learning-updates.md#ordinary-search-preferred-too-many-wrong-folds) and [sharing hidden state](../hypotheses/traced-learning-updates.md#what-happens-when-the-execution-engine-sees-the-computation) | `ufl-results.json`, `ufs-results.json`, `uft-results.json` | `ufl.py`, `ufsjob.py`, `ufsgrid.py`, `tick.py`, `tick-src/probe.cpp`, `uftjob.py`, `uftgrid.py` |
| [Shared summaries with every routine](../hypotheses/traced-learning-updates.md#the-diluted-savings-cover-discovery-narrowly) | `ufu-results.json` | `ufujob.py`, `ufugrid.py` |
| [Combining answers and processing the next item](../hypotheses/traced-learning-to-merge-answers.md#the-two-halves-can-be-easier-to-combine-than-the-raw-items) | `umx-results.json`, `umy-results.json`, `ums-replay.json` | `umx.py`, `umy.py`, `ums.py` |
| [Transfer to Python](../hypotheses/traced-learning-to-merge-answers.md#the-old-program-helps-on-python-procedures-too) | `umr-results.json` | `umr.py`, `plot-processing-the-new-item.py` |
| [Edits with a tree](../hypotheses/traced-learning-to-merge-answers.md#what-to-recompute-after-an-edit) | `umz-results.json`, `umz-independent.json`, `umz-verified.json` | `umzjob.py`, `umzgrid.py`, `umzcheck.py`, `umzcompare.py`, `plot-repair-after-an-edit.py` |
| [Filling in a fourth answer](../hypotheses/traced-learning-analogies.md#all-the-confirmed-rules-are-the-same) | `anx-results.json`, `any-results.json` | `anx.py`, `any.py`, `plot-filling-the-fourth-answer.py` |
| [Adjusting a proposal](../hypotheses/traced-learning-analogies.md#adjustment-missed-every-unanswered-request) | `anz-offers.json`, `anz-grade.json` | `analogy.py`, `analogy-src/experiments/traced_fragments/search.cpp`, `anz.py`, `anzcheck.py` |
| [Predicting continuations](../hypotheses/traced-learning-predictive-state.md#predicting-future-answers-recovers-updates-that-a-single-answer-cannot) | `wax-results.json` | `response_basis.py`, `wax.py`, `plot-predicting-continuations.py` |
| [Sharing responses and testing overlap](../hypotheses/traced-learning-predictive-state.md#predicting-a-continuation-and-borrowing-a-summary-help-different-routines) | `way-results.json`, `waz-results.json`, `wap-results.json` | `wayretry.py`, `wazfix.py`, `wapverify.py`, `plot-sharing-the-response.py` |
| [Edits with all procedures requested](../hypotheses/traced-learning-to-merge-answers.md#tree-updates-still-pay-when-every-answer-is-requested) | `umw-results.json` | `umwjob.py`, `umwgrid.py` |
| [Choosing continuation tests](../hypotheses/traced-learning-predictive-state.md#smaller-fixed-tables-compete-on-numbers-less-on-text) | `wac-results.json`, `wad-results.json` | `wac.py`, `wadfix.py`, `plot-choosing-a-continuation.py` |
| [Timing learned predictions](../hypotheses/traced-learning-predictive-state.md#the-cost-of-answering-at-every-step) | `was2-results.json`, `was2-live.log` | `was2job.py`, `was2grid.py`, `response_fast.py`, `tick.py`, `plot-paying-for-predictions.py` |
| [Sharing state and teaching a readout](../hypotheses/traced-learning-predictive-state.md#several-programs-can-share-one-smaller-state) | `wsx-results.json`, `wsy-teach.json`, `wsy-results.json` | `wsbasis.py`, `wsx.py`, `wsy.py`, `wsycheck.py`, `plot-sharing-predictions.py` |
| [Checking transfer to Python and fixed statistics](../hypotheses/traced-learning-predictive-state.md#simple-statistics-explain-the-entire-python-transfer) | `wsz-frozen.json`, `wsz-results.json`, `wsq-results.json`, `wsp-results.json` | `wszt.py`, `wszcheck.py`, `wsq.py`, `wsp.py` |
| [Timing shared states](../hypotheses/traced-learning-predictive-state.md#smaller-rational-state-costs-more-on-both-clocks) | `wsb-results.json`, `time-shared-state.log` | `wsbjob.py`, `wsbgrid.py`, `shared_fast.py` |
| [Replacing fractions with integer coordinates](../hypotheses/traced-learning-predictive-state.md#integer-coordinates-avoid-division-with-more-terms) | `wsi-results.json`, `wsj-results.json` | `wshull.py`, `wsi.py`, `wsjjob.py`, `wsjgrid.py` |
| [Discovering and checking reversible edits](../hypotheses/traced-learning-predictive-state.md#some-edits-need-no-history) | `wse-results.json`, `wst-results.json`, `wepub-results.json` | `wsedit.py`, `wse.py`, `wstjob.py`, `wstgrid.py`, `edit_fast.py`, `wepub.py` |
| [Edits across the full collection](../hypotheses/traced-learning-predictive-state.md#undoing-helps-when-all-procedures-must-answer) | `wsf-results.json`, `time-all-edits.log` | `wsfjob.py`, `wsfgrid.py`, `plot-undoing-an-item.py` |
| [Changing coordinates](../hypotheses/traced-changing-coordinates.md#changes-of-coordinates-reproduce-familiar-answers) | `coa-complete.json`, `coa-check.json`, `coa-offers.json`, `coa-grade.json` | `coafix.py`, `coa-src/probe.cpp`, `cobank.py`, `cotest.py`, `coap.py`, `coag.py` |
| [Size limits](../hypotheses/traced-learning-space-bounds.md#most-submissions-use-values-on-the-scale-of-the-request) | `scp-learn.json`, `scp-confirm.json`, `scp-tune.json` | `scplearn.py`, `scpwhy.py`, `scppatch.py`, `scpentry.py`, `scpgrid.py` |
| [Learning size limits live](../hypotheses/traced-learning-space-bounds.md#learning-the-limit-cuts-time-and-costs-a-little-accuracy) and [typed transfer](../hypotheses/traced-learning-space-bounds.md#relearning-the-limit-on-typed-lists-restores-solves-without-saving-time) | `scq-results.json`, `scq-replay.json`, `sct-results.json`, `scw-tune.json` | `scqfit.py`, `scqpatch.py`, `scqentry.py`, `scqgrid.py`, `scqverify.py`, `sctgrid.py`, `sctlive.py`, `sctengine.py`, `scwlearn.py`, `scwpatch.py`, `scwgrid.py` |
| [Nonlinear combinations](../hypotheses/traced-learning-to-read-answers.md) | `wnb-frozen.json`, `wnb-results.json` | `wnbase.py`, `wnb.py`, `wnbcheck.py` |
| [Double checks and feature controls](../hypotheses/traced-learning-to-read-answers.md#simple-arithmetic-accounts-for-all-transfer-to-python) | `wnc-results.json`, `wnd-results.json`, `wne-results.json` plus each corresponding `-frozen.json` | `wnc.py`, `wnccheck.py`, `wnd.py`, `wndcheck.py`, `wne.py`, `wnecheck.py` |
| [Changes to list and text answers](../hypotheses/traced-learning-local-changes.md) | `wxs-results.json`, `wxt-results.json`, `wxt-bills.json`, `wxt-example.json`, `wxu-results.json`, `wxv-results.json` | `wxsbase.py`, `wxs.py`, `wxscheck.py`, `wxtbase.py`, `wxt.py`, `wxtcheck.py`, `wxtbill.py`, `wxtdemo.py`, `wxu.py`, `wxuverify.py`, `wxv.py`, `wxvcheck.py` |
| [Costs to produce all the answers](../hypotheses/traced-learning-local-changes.md#the-learned-change-saves-more-time-after-sharing-the-inputs) | `wxw-results.json`, `wxx-timed.json`, `wxx-verified.json`, `wxy-results.json` | `wxw.py`, `wxwcheck.py`, `wxxjob.py`, `wxxgrid.py`, `wxxcheck.py`, `wxybank.py`, `wxyjob.py`, `wxygrid.py` |
| [Removing the training square](../hypotheses/traced-learning-local-changes.md#learning-from-the-axes-misses-both-targets) | `wxz-results.json`, `wya-frozen.json`, `wya-results.json` | `wxz.py`, `wxzcheck.py`, `wya.py`, `wyacheck.py` |
| [Asking for an argument](../hypotheses/traced-refining-examples.md#deferred-work-pays-for-a-longer-search) | `kmj-report.json`, `kmk-frozen.json`, `kmk-report.json` | `kmjvariant.py`, `kmjbuild.py`, `kmjentry.py`, `kmjgrid.py`, `kmkgrid.py` |
| [Public replay of the index](../hypotheses/traced-refining-examples.md#the-public-command-also-pays-for-125k) | `kmp-frozen.json`, `kmp-report.json` | `kmpgrid.py` |
| [Index on traced dev](../hypotheses/traced-refining-examples.md#cheaper-backward-requests-also-transfer-to-dev) | `kmr-frozen.json`, `kmr-verified.json` | `kmrgrid.py` |
| [Index with a verified learner](../hypotheses/traced-refining-examples.md#the-verified-pass-gets-cheaper-too) | `kvs-frozen.json`, `kvs-report.json` | `kvsgrid.py` |
| [Dev composition audit](../hypotheses/traced-practice-horizon.md#the-longer-search-gains-beyond-direct-reuse-on-dev) | `kmrreuse-effects.json`, `kmrreuse-audit.json` | `kmrreuse.py`, `directreuse.py` |
| [Remembering a predicted answer](../hypotheses/traced-learning-nonlinear-state.md#what-the-predictions-remember) | `wns-frozen.json`, `wns-report.json`, `wnt-diagnosis.json` | `wns.py`, `wnscheck.py`, `wnt.py` |
| [Python examples for a stack learner](../hypotheses/traced-teaching-between-machines.md#a-course-pays-for-itself-on-one-translation-job) | `xca-opportunity.json`, `xcb-frozen.json`, `xcb-report.json`, `xcc-bills.json`, `xcc-check.json` | `xca.py`, `xcb.py`, `xcbcheck.py`, `pricing-the-course.sh` |
| [Python lessons on traced training](../hypotheses/traced-teaching-between-machines.md#the-original-operations-help-at-equal-attempts-but-fail-to-repay-the-course) | `xcd-rates.json`, `xce-bills.json`, `xce-rates.json` | `xcdgrid.py`, `first-job-with-python.sh` |
| [When a learned call is needed](../hypotheses/traced-need-for-an-invention.md#most-used-functions-are-replaceable-with-a-larger-cost-inside-a-composition) | `nei-fold0.json`, `nei-fold1.json`, `nei-fold2.json`, `nei-effects.json` | `nei.py`, `neieffects.py` |
| [Forecasting losses after withdrawal](../hypotheses/traced-need-for-an-invention.md#predicting-the-loss-from-practice-alone) | `nep-ranks.json`, `nep-effects.json` | `nep.py` |
| [Choosing an exam from the pupil’s own programs](../hypotheses/traced-choosing-demonstrations.md#the-exam-helps-inventions-on-average-but-loses-on-missing-basics) | `exh-report.json`, `exi-report.json`, `exi-frozen.json` | `exhdesign.py`, `exigrid.py`, `exicheck.py` |
| [Learning a hidden function through the programs that call it](../hypotheses/traced-learning-from-callers.md#matching-average-recovery-without-intermediate-answers) | `clf-report.json`, `clg-report.json`, `clh-report.json`, `cli-disjoint.json` | `clasketch.py`, `cle.py`, `clfnative.cpp`, `clfgoal.py`, `clfcheck.py`, `cli.py` |
| [Trying the reconstructed functions on ordinary requests](../hypotheses/traced-learning-from-callers.md#the-recovered-library-retains-less-than-half-the-gain-on-ordinary-synthesis) | `clj-frozen.json`, `clj-report.json` | `cljprep.py`, `cljstudent.py`, `cljgrid.py`, `cljread.py` |
| [Repair from whole-program answers](../hypotheses/traced-learning-from-callers.md#reusing-functions-saved-time-across-teachers) | `cll-transfer.json`, `cln-transfer.json`, `clo-transfer.json`, `clm-assessment.json` | `clkjob.py`, `cllgrid.py`, `clngrid.py`, `clncheck.py`, `clm.py` at `971dce6` |
| [Public repair solver](../hypotheses/traced-learning-from-callers.md#the-public-implementation-preserved-every-decision) | `clp-transfer.json`, `clq-transfer.json`, `clr-transfer.json` | `public-callers.sh`, `clpjob.py`, `clpgrid.py`, `clncheck.py` |
| [Hiding function names](../hypotheses/traced-learning-from-callers.md#reuse-survives-hiding-the-names) | `cls-transfer.json`, `clt-transfer.json`, `clu-transfer.json` | `anonymous-callers.sh`, `clsjob.py`, `clsgrid.py`, `clscheck.py` |
| [Recovering random parts](../hypotheses/traced-learning-from-callers.md#testing-one-example-first-makes-broad-reuse-pay) | `clv-transfer.json`, `clw-transfer.json`, `clw-exclusions.json` | `clvpack.py`, `clwpack.py`, `clwgrid.py`, `clwjob.py`, `clwcheck.py`, `clwreference.py` |
| [Alternative expressions as targets](../hypotheses/traced-recoding-solutions.md#the-shortest-explanation-passes-a-first-screen) | `eqa-fit.json`, `eqa-results.json` | `eqcollector.py`, `eqaentry.py`, `eqafit.py`, `eqaverify.py` |
| [Public solver with unnamed components](../hypotheses/traced-learning-from-callers.md#the-public-repair-solver-saves-both-time-and-errors) | `clx-frozen.json`, `clx-transfer.json` | `clxgrid.py`, `clxjob.py`, `clxcheck.py` |
| [Pricing from shorter explanations](../hypotheses/traced-recoding-solutions.md#shorter-lessons-do-not-improve-the-next-search) | `eqb-report.json` | `paying-for-short-expressions.sh`, `eqbentry.py`, `eqbgrid.py` |
| [One change to a previous solution](../hypotheses/traced-recombining-solutions.md#even-arbitrary-input-reassignment-leaves-new-combinations) | `rpa-report.json`, `rpb-report.json` | `rpaanalyze.py`, `rpbanalyze.py` |
| [First-use scheduling](../hypotheses/traced-refining-examples.md#longer-search-still-fits-with-the-original-stopping-rule) | `tla-report.json`, `tlb-report.json`, `tld-report.json`, `tlq-report.json` | `tlagrid.py`, `tlbgrid.py`, `tldgrid.py`, `tlqgrid.py` |
| [Depending on two learned functions](../hypotheses/traced-need-for-an-invention.md#a-solution-needed-two-functions-learned-from-different-sources) | `nej-pairs.json` | `nej.py` |
| [First use on dev](../hypotheses/traced-refining-examples.md#type-delays-transfer-to-dev-but-more-search-barely-changes-solves) | `tle-frozen.json`, `tle-verified.json` | `tlegrid.py` |
| [Removing calls from new combinations](../hypotheses/traced-need-for-an-invention.md#the-same-new-combinations-can-also-cause-errors) | `nek-effects.json` | `nek.py` |
| [Savings by price policy](../hypotheses/traced-refining-examples.md#request-specific-prices-make-more-work-avoidable) | `tlm-report.json` | `tlmgrid.py` |
| [Verified learner with both scheduling changes](../hypotheses/traced-refining-examples.md#both-scheduling-changes-pay-for-the-verified-learner) | `tlv-report.json` | `tlvgrid.py` |
| [Invented exercises](../hypotheses/traced-practising-on-new-inputs.md#the-single-call-gain-disappears-on-the-other-orders) | `wpa-results.json`, `wpb1-results.json`, `wpb2-results.json` | `play_pairs.py`, `wpagrid.py`, `play_direct.py`, `wpbgrid.py` |
| [Work saved on identical programs](../hypotheses/traced-need-for-an-invention.md#calls-save-search-where-they-appear-and-cost-search-elsewhere) | `nel-report.json`, `nem-report.json` | `nel.py`, `nem.py` |
| [Predicting the advantage of a library](../hypotheses/traced-need-for-an-invention.md#earlier-work-predicts-gains-even-when-it-predicts-little-about-use) | `nen-results.json`, `neo-results.json`, `ner-results.json` | `nen.py`, `neo.py`, `ner.py` |
| [Verified dev timing](../hypotheses/traced-refining-examples.md#the-verified-learner-keeps-6750-on-dev-at-lower-cost) and [waiting for a consumer](../hypotheses/traced-refining-examples.md#a-finer-schedule-saves-little-over-the-price-bound) | `tlu-frozen.json`, `tlu-verified.json`, `tma-report.json` | `tlugrid.py`, `tmavariant.py`, `tmagrid.py` |
| [Same scheduler for corrected practice](../hypotheses/traced-refining-examples.md#one-pass-still-wins-the-short-job-with-the-same-scheduler) | `tlw-verified.json` | `tlwgrid.py` |
| [Compiling both learners](../hypotheses/traced-learning-predictive-state.md#the-predictive-learner-covers-more-expensive-routines) | `wat-results.json`, `wat-check.json` | `watjob.py`, `watgrid.py`, `watexec.py`, `wat-batch.cpp` |
| [Selecting questions for new inputs](../hypotheses/traced-learning-predictive-state.md#the-smaller-query-set-transfers-to-numbers-and-text) | `wav-results.json`, `wqy-results.json`, `wqy-exceptions.json` | `wav.py`, `wqy.py`, `wqyinspect.py` |
| [Time saved by selecting queries](../hypotheses/traced-learning-predictive-state.md#choosing-questions-also-reduces-learning-time) | `wqz-results.json` | `wqzjob.py`, `wqzgrid.py` |
| [Choosing histories and finding missed interactions](../hypotheses/traced-learning-predictive-state.md#tests-between-distinct-behaviors-recover-the-missed-text-rules) | `wra-results.json`, `wrb-results.json`, `wrc-results.json` | `wra.py`, `wrb.py`, `wrc.py` |
| [Public sparse discovery and timing](../hypotheses/traced-learning-predictive-state.md#sparse-discovery-is-faster-even-after-validation-on-stack) | `wrd-results.json`, `wre-results.json`, `wre-traces.json` | `wrd.py`, `wrejob.py`, `wregrid.py` |
| [Repair by replay or by checking coordinates](../hypotheses/traced-learning-predictive-state.md#repair-preserves-the-speedup-on-stack-and-text) | `wrf-results.json`, `wrg-results.json`, `wrh-results.json`, `wri-results.json` | `wrf.py`, `wrg.py`, `wrhjob.py`, `wrhgrid.py`, `wri.py` |
| [Local repair and a length-matched control](../hypotheses/traced-learning-predictive-state.md#matching-the-length-of-a-failure-was-enough-here) | `wrj-results.json` | `wrj.py` |
| [Randomized delays of learned functions](../hypotheses/traced-pricing-by-intervention.md#the-original-prices-already-separate-useful-functions-on-tune) | `d28aeffects.json`, `d28b-effects.json` | `d28agrid.py`, `d28feat.py`, `d28analysis.py`, `d28bgrid.py`, `d28read.py` |
| [Evidence from paired examples](../hypotheses/traced-pairing-evidence.md#predicting-the-actions-better-did-not-improve-search) | `d28c-loss.json`, `d28d10-effects.json`, `d28d100-effects.json` | `d28cgrid.py`, `d28cf.py`, `d28basis.py`, `d28dentry.py`, `d28dgrid.py` |
| [Learned operations inside loops](../hypotheses/traced-hidden-loop-results.md#the-benefit-of-filling-a-miss-comes-from-ordinary-operations) | `d28e-grade.json`, `d28f-grade.json`, `d28f-compare.json` | `d28e.py`, `d28f.py`, `d28eval.py`, `d28compare.py` |
| [Remembering plausible readouts](../hypotheses/traced-hidden-loop-results.md#ordinary-search-wins-on-excluded-sources) | `d28g-results.json`, `d28h-results.json`, `d28i-results.json`, `d28j-results.json`, `d28j-audit.json` | `d28timed.py`, `d28igrid.py`, `d28jgrid.py`, `d28jread.py` |
| [Selective verification in practice](../hypotheses/traced-selective-verification.md#same-dev-answers-with-less-verification-work) | `d28k-provisional.json`, `d28k-results.json`, `d28l-results.json`, `d28m-results.json` | `d28teacher.py`, `d28k.py`, `d28lgrid.py`, `d28public.py`, `d28mgrid.py` |
| [Reinvesting verification savings](../hypotheses/traced-selective-verification.md#trajectories-alone-nearly-tie-the-filtered-learner) | `d28n-frozen.json`, `d28n-results.json`, `d28o-frozen.json`, `d28o-results.json` | `d28ngrid.py`, `d28ogrid.py`, `d28oentry.py`, `d28ofit.py` |
| [Shorter verified job on dev](../hypotheses/traced-selective-verification.md#a-shorter-dev-job-improves-from-6350-to-6583) | `d28p-frozen.json`, `d28p-results.json`, `d28p.log`, `d28presume.log` | `d28pgrid.py`, `d28presume.py`, `d28public.py`, `d28ogrid.py` |
| [How much late practice teaches](../hypotheses/traced-when-to-stop-practice.md#early-programs-predict-frequencies-and-miss-useful-procedures) | `d28q-results.json`, `d28qfix.log` | `d28qfix.py` |
| [Feedback and discovery](../hypotheses/traced-feedback-and-discovery.md#corrections-changed-the-programs-discovered-later) | `d28s-fits.json`, `d28s-results.json` | `d28sfit.py`, `d28sgrid.py` |
| [Short practice and complete jobs](../hypotheses/traced-when-to-stop-practice.md#more-search-did-not-restore-the-value-of-longer-practice) | `d28r-results.json`, `d28t-frozen.json`, `d28t-results.json` | `d28rgrid.py`, `d28tgrid.py`, `d28ngrid.py`, `d28public.py` |
| [Selecting training examples](../hypotheses/traced-teaching-constraints.md#the-ranker-chooses-longer-examples-for-a-small-gain) | `d28wfix-results.json` | `d28wfix.py` |
| [Delayed filtering at full cost](../hypotheses/traced-feedback-and-discovery.md#extra-search-outweighs-filtering-only-at-the-end) | `d28u2-frozen.json`, `d28u2-results.json` | `d28u2grid.py`, `d28u2entry.py`, `d28u2entry.sh` |
| [Which discoveries help](../hypotheses/traced-when-to-stop-practice.md#deeper-practice-also-teaches-when-to-use-a-function) | `d28v-fits.json`, `d28v-results.json` | `d28vfit.py`, `d28vgrid.py` |
| [Predicting deeper practice](../hypotheses/traced-predicting-practice-value.md#predicting-returns-from-the-request-missed-the-target) | `d28x-results.json` | `d28xgrid.py` |
| [Early exits in practice](../hypotheses/traced-when-to-stop-practice.md#verification-rescued-every-displaced-practice-solution) | `d28y-results.json`, `d28z-pilot.json`, `d28z-frozen.json`, `d28z-results.json` | `d28ygrid.py`, `d28zfix.py`, `d28zentry.py`, `nativez.py` |
| [Feedback on a rejected shortcut](../hypotheses/traced-feedback-and-discovery.md#counterexamples-improve-retries-without-improving-transfer) | `d28aa-results.json` | `d28aagrid.py`, `d28aaentry.py` |
| [Learning when to accept an early solution](../hypotheses/traced-pricing-answers.md#predicting-mistakes-keeps-the-solve-rate-in-replay) | `d28ab-results.json` | `d28abgrid.py`, `d28abentry.py`, `nativez.py` |
| [Checking the first answer on arrival](../hypotheses/traced-pricing-answers.md#live-acceptance-with-a-cutoff-learned-on-training-proposals) | `d28ac-pilot.json`, `d28ad-results.json`, `d28ae-results.json` | `d28acrule.py`, `d28acentry.py`, `d28acgrid.py`, `d28adfix.py`, `d28aefit.py`, `d28aegrid.py` |
| [Reusing complete answers during practice](../hypotheses/traced-episodic-memory.md#complete-answers-recur-mainly-on-cheap-requests) and [learning temporary prices](../hypotheses/traced-feedback-and-discovery.md#the-temporary-guide-solves-more-and-teaches-less) | `d28ag-results.json`, `d28af-pilot.json` | `d28aggrid.py`, `d28afentry.py`, `d28affix.py` |
| [Changing the solved set or the path to a solution](../hypotheses/traced-feedback-and-discovery.md#the-temporary-guide-favors-paths-that-it-already-likes) | `d28ah-results.json`, `d28ah-fits.json` | `d28ahfit.py`, `d28ahgrid.py` |
| [Compact error predictor](../hypotheses/traced-pricing-answers.md#two-numbers-predict-mistakes-and-miss-some-good-exits) and [requesting examples in Python](../hypotheses/traced-pricing-answers.md#an-error-in-python-need-not-be-repairable) | `d28ak-results.json`, `d28alcheck-results.json` | `d28akgrid.py`, `d28algrid.py`, `d28alcheck.py` |
| [Learning substitutions by imitating practice programs](../hypotheses/traced-learning-rewrites.md#a-fresh-panel-misses-errors-that-new-callers-expose) | `d28am-rules.json`, `d28am-results.json` | `d28amlearn.py`, `d28amtest.py` |
| [Generating related tests](../hypotheses/traced-learning-rewrites.md#cheap-inputs-expose-the-failures-that-random-probes-missed) | `d28an-probes.json`, `d28an-results.json` | `d28angrid.py` |
| [Practice followed by distinct deployments](../hypotheses/traced-pricing-answers.md#reuse-saves-time-and-matches-solves-after-reinvestment) | `d28ai-pilot.json`, `d28ai-frozen.json`, `d28ai-results.json` | `d28aicore.py`, `d28aigrid.py` |
| [Charging for measured execution work](../hypotheses/traced-pricing-execution.md#paying-attention-to-execution-saves-time-and-loses-longer-solutions) | `d28aj-results.json` | `d28ajgrid.py`, `d28ajentry.py`, `d28ajnative.py` |
| [Full practice and one dev deployment with a learned stopping rule](../hypotheses/traced-pricing-answers.md#the-predictor-saves-deployment-time-on-dev-and-preserves-the-same-successes) | `d28ao-frozen.json`, `d28ao-results.json` | `d28aocost.py`, `d28aoreport.py` |
| [Predicting and charging for execution on the current request](../hypotheses/traced-pricing-execution.md#a-better-estimate-of-cost-still-loses-longer-solutions) | `d28ap-results.json`, `d28aq-results.json` | `d28apgrid.py`, `d28aqgrid.py`, `d28aqentry.py` |
| [When to verify during practice](../hypotheses/traced-when-to-stop-practice.md#earlier-checks-preserve-practice-solves-but-change-the-lessons) | `d28ar-results.json` | `d28argrid.py`, `d28arnative.py`, `d28arentry.py` |
| [Discovering how constants vary together](../hypotheses/traced-learning-rewrites.md#varying-the-numbers-recovers-a-family-of-shortcuts) | `d28as-fit.json`, `d28as-results.json` | `d28asgrid.py` |
| [Using counts to precondition the optimization](../hypotheses/traced-fitting-search-prices.md#counting-each-action-makes-a-difference-to-the-optimizer) | `d28au-results.json` | `d28augrid.py`, `d28auopt.py` |
| [Combining parameters of two successive calls](../hypotheses/traced-learning-rewrites.md#learning-how-successive-filters-combine) | `d28at-fit.json`, `d28at-results.json`, `d28atdiag-results.json` | `d28atgrid.py`, `d28atdiag.py` |
| [Fitting from cold and prepared data](../hypotheses/traced-fitting-search-prices.md#the-quicker-fit-preserved-every-submitted-program) | `d28av-results.json` | `d28aventry.py`, `d28avgrid.py`, `d28auopt.py` |
| [The public price fit including all costs](../hypotheses/traced-fitting-search-prices.md#the-public-fit-preserves-submissions-and-cuts-elapsed-time) | `d28aw-frozen.json`, `d28aw-results.json` | `d28awgrid.py` |
| [Using incoming requests in place of old ones](../hypotheses/traced-adapting-from-predictions.md#the-incoming-batch-can-stand-in-for-earlier-questions) | `d28ay-results.json` | `d28aycore.py`, `d28aygrid.py`, `d28ayopt.py` |
| [Public price fit on both dev jobs](../hypotheses/traced-fitting-search-prices.md#the-quicker-fit-gives-the-same-programs-on-traced-dev) | `d28ax-frozen.json`, `d28ax-results.json` | `d28axgrid.py`, `d28awgrid.py` |
| [Searching with the updated policy](../hypotheses/traced-adapting-from-predictions.md#small-updates-matched-solves-with-less-fitting) | `d28az-results.json`, `d28az-fits.json` | `d28azgrid.py`, `d28azfit.py`, `d28azopt.py` |
| [Error over repeated updates](../hypotheses/traced-adapting-from-predictions.md#an-approximate-teacher-passes-its-mistakes-forward) | `d28ba-results.json` | `d28bacore.py`, `d28bagrid.py` |
| [Matching on earlier requests](../hypotheses/traced-adapting-from-predictions.md#a-few-old-questions-reduce-drift) | `d28bb-results.json` | `d28bbcore.py`, `d28bbgrid.py` |
| [Updating from changes in old programs](../hypotheses/traced-adapting-from-predictions.md#signed-changes-reproduce-refitting-when-all-requests-remain) | `d28be-results.json` | `d28becore.py`, `d28begrid.py` |
| [Learning a feature basis](../hypotheses/traced-learning-a-basis.md#agreement-across-sources-predicts-actions-in-a-new-vocabulary) | `d28bf-results.json` | `d28bfgrid.py`, `d28bfcore.py`, `d28basis.py` |
| [Charging the whole update](../hypotheses/traced-adapting-from-predictions.md#a-small-update-saves-storage-but-has-no-clear-solve-advantage) | `d28bc-frozen.json`, `d28bc-results.json` | `d28bcgrid.py`, `d28bcservice.py`, `d28bcupdate.py` |
| [Correcting for feature correlation](../hypotheses/traced-learning-a-basis.md#accounting-for-correlated-features-narrows-the-loss-gap) | `d28bg-results.json` | `d28bgcore.py`, `d28bggrid.py` |
| [Search after a stream of updates](../hypotheses/traced-adapting-from-predictions.md#a-small-memory-improves-on-replaying-the-same-requests) | `d28bd-fits.json`, `d28bd-results.json` | `d28bdcore.py`, `d28bdgrid.py` |
| [Transferring a basis between languages](../hypotheses/traced-learning-a-basis.md#a-stack-basis-predicts-typed-actions-better-than-input-pca) | `d28bir-results.json` | `d28bircore.py`, `d28birgrid.py`, `cxforecast.py`, `d28bhentry.py` |
| [Small policies after practice](../hypotheses/traced-learning-a-basis.md#a-small-fitted-basis-nearly-ties-the-full-search-policy) | `d28bh-results.json` | `d28bhgrid.py`, `d28bhentry.py`, `d28bhentry.sh` |
| [Checkpoint precision](../hypotheses/traced-learning-a-basis.md#rounding-the-full-model-also-saves-half-the-file) | `d28bj-results.json` | `d28bjgrid.py` |
| [Compressing a growing policy](../hypotheses/traced-learning-a-basis.md#choosing-the-basis-early-loses-predictive-information) | `d28bk-results.json` | `d28bkgrid.py`, `d28bkcore.py` |
| [Live transfer of stack features](../hypotheses/traced-learning-a-basis.md#better-forecasts-did-not-transfer-to-live-search) | `d28bl-results.json` | `d28blgrid.py`, `d28blcore.py`, `d28bllive.py`, `d28blcheck.py` |
| [Precision and total cost](../hypotheses/traced-learning-a-basis.md#less-fitting-work-at-equal-precision-survives-the-timing-repeats) | `d28bm-frozen.json`, `d28bm-results.json` | `d28bmgrid.py`, `d28bmentry.py`, `d28bmentry.sh` |
| [Choosing a policy](../hypotheses/traced-selecting-a-policy.md#confidence-does-not-resolve-the-disagreements) | `d28bn-results.json` | `d28bngrid.py` |
| [A learned feature metric](../hypotheses/traced-learning-a-basis.md#a-soft-preference-helps-new-actions-alone) | `d28bo-results.json` | `d28bogrid.py`, `d28bocore.py` |
| [Compact solver on traced dev](../hypotheses/traced-learning-a-basis.md#a-smaller-policy-on-traced-dev-takes-less-time-to-fit-and-more-cpu-overall) | `d28bp-frozen.json`, `d28bp-results.json` | `d28bpgrid.py`, `d28bmentry.py`, `d28bmentry.sh` |
| [Step credit from final outcomes](../hypotheses/traced-credit-from-outcomes.md#choosing-by-step-probabilities-loses-solutions) | `d28bq-results.json`, `d28bq-check-results.json` | `d28bqgrid.py`, `d28bqprep.py`, `d28bqobs.py`, `d28bqfit.py`, `d28bqcheck.py` |
| [Localizing actual repairs](../hypotheses/traced-credit-from-outcomes.md#the-estimated-step-risks-miss-the-sites-of-later-repairs) | `d28br-results.json` | `d28brfix.py`, `d28bqobs.py` |
| [Position and credit](../hypotheses/traced-credit-from-outcomes.md#earlier-steps-only-look-informative-against-their-ancestors) | `d28bs-results.json` | `d28bsgrid.py`, `d28brfix.py` |
| [Ambiguous steps](../hypotheses/traced-resolving-ambiguity.md#ambiguity-is-easy-to-generate-and-less-common-in-real-repairs) | `d28bt-results.json` | `d28btgrid.py`, `d28btcore.py` |
| [Choosing among ambiguous steps](../hypotheses/traced-resolving-ambiguity.md#context-helps-identify-the-original-step-but-switching-loses-ground) | `d28bu-results.json` | `d28bugrid.py`, `d28bucore.py` |
| [End or reuse](../hypotheses/traced-learning-when-to-finish.md#a-cheaper-route-to-shared-successes-saves-little-overall) | `d28bv-results.json` | `d28bvgrid.py`, `d28bvsrc2.py`, `d28bvfit.py`, `d28bvlive.py`, `d28bvcell.sh` |
| [Choosing searches to extend](../hypotheses/traced-compute-allocation.md#cheap-executions-identify-better-extensions-than-the-next-price) | `d28bw-results.json`, `d28bw-prefix.json` | `d28bwprefix2.py`, `d28bwcompare.py` |
| [Allocating from practice counts](../hypotheses/traced-compute-allocation.md#a-threshold-from-a-cheaper-policy-survives-the-change-in-workload) | `d28bx-results.json`, `d28bx-practice.json` | `d28bxpractice.py`, `d28bxcompare.py` |
| [Extending inexpensive searches](../hypotheses/traced-compute-allocation.md#the-live-scheduler-fits-the-150k-budget-by-a-narrow-margin) | `d28by-bills.json`, `d28by-results.json` | `d28bygrid.py`, `d28bylive.py`, `d28bycell.sh`, `d28bysrc.py`, `d28byscore.py` |
| [Public search allocation](../hypotheses/traced-compute-allocation.md#public-allocation-reproduces-the-choices-but-misses-budget-in-one-order) | `d28bz-bills.json`, `d28bz-results.json` | `d28bzgrid.py`, `d28bzscore.py`, `d28bzprobe.py` |
| [Frozen allocation on dev](../hypotheses/traced-compute-allocation.md#the-practice-cutoff-does-not-improve-traced-dev) | `d28ca-bills.json`, `d28ca-results.json` | `d28cagrid.py` |
| [Allocation in practice](../hypotheses/traced-predicting-practice-value.md#extending-inexpensive-practice-at-50k-kept-the-later-solve-rate) | `d28cb-bills.json`, `d28cb-results.json` | `d28cbgrid.py` |
| [Transfer of search allocation](../hypotheses/traced-compute-allocation.md#a-large-extension-fails-to-transfer-to-typed-lists) | `d28cc-results.json` | `d28cclive.py`, `d28cccheck.py`, `d28ccgrid.py` |
| [Gradual search limits](../hypotheses/traced-compute-allocation.md#spreading-out-the-allowance-helps-typed-lists) | `d28ce-results.json` | `d28cebase.py`, `d28cegrid.py` |
| [Learning from incomplete histories](../hypotheses/traced-learning-from-stopped-searches.md#accounting-for-early-stops-helps-but-cuts-off-later-learning) | `d28cg-results.json` | `d28cgrate.py`, `d28cggrid.py`, `d28cgdata.py` |
| [Calibration after stopping](../hypotheses/traced-learning-from-stopped-searches.md#recalibration-restores-exposure-but-does-not-beat-cost-alone) | `d28ch-results.json` | `d28chmodel.py`, `d28chgrid.py` |
| [Rare interaction repair](../hypotheses/traced-learning-predictive-state.md#a-rare-failure-teaches-more-than-a-sequence-of-the-same-length) | `d28ci-results.json` | `d28cifix.py`, `d28cirarefix.py` |
| [Reusing a counterexample](../hypotheses/traced-learning-predictive-state.md#asking-about-the-same-error-twice-recovers-the-missing-state) | `d28cj-results.json` | `d28cjcover.py`, `d28cjgrid.py` |
| [Reinvest practice savings](../hypotheses/traced-predicting-practice-value.md#cheaper-practice-pays-for-a-longer-deployment) | `d28cd-results.json`, `d28cd-bills.json` | `d28cdfix.py`, `d28cdscore.py`, `d28cdentry.py` |
| [Transfer to other updates](../hypotheses/traced-learning-predictive-state.md#repetition-also-teaches-a-switch-but-can-create-a-third-match) | `d28ck-results.json` | `d28ckaux.py`, `d28ckgrid.py` |
| [Live typed compute allocation](../hypotheses/traced-compute-allocation.md#the-live-typed-learner-does-not-clear-both-controls) | `d28cf-bills.json`, `d28cf-results.json` | `d28cfgrid.py`, `d28cflive.py`, `d28cfcheck.py`, `d28cfscore.py` |
| [Practice transfer on traced dev](../hypotheses/traced-predicting-practice-value.md#the-practice-extension-loses-longer-programs-on-traced-dev) | `d28cl-bills.json`, `d28cl-results.json` | `d28clgrid.py`, `d28clscore.py`, `d28cdfix.py` |
| [What a failed program solves](../hypotheses/traced-relative-feedback.md#relabeling-alone-beats-the-contrast-on-action-loss) | `d28cn-results.json` | `d28cncore.py`, `d28cnopt.py`, `d28cngrid.py` |
| [Repeated questions on real programs](../hypotheses/traced-learning-predictive-state.md#repetition-does-not-help-the-programs-found-by-search) | `d28cm-results.json`, `d28cm-audit.json` | `d28cmgrid.py`, `d28cmaudit.py` |
| [Retaining failed programs](../hypotheses/traced-relative-feedback.md#keeping-the-failed-path-explains-the-better-predictions) | `d28co-results.json` | `d28cofix.py`, `d28cncore.py` |
| [Keeping rejected paths in live search](../hypotheses/traced-relative-feedback.md#lower-loss-on-operations-can-lead-to-earlier-wrong-answers) | `d28cp-results.json` | `d28cpgrid.py`, `d28cofix.py` |
| [Soft targets after errors](../hypotheses/traced-relative-feedback.md#training-on-the-mean-action-distribution-helps-on-tune) | `d28cq-results.json` | `d28cqgrid.py` |
| [Smoothing on excluded sources](../hypotheses/traced-relative-feedback.md#the-smoothing-gain-disappears-on-excluded-sources) | `d28cr-results.json` | `d28crgrid.py`, `d28cncore.py` |
| [Transductive output judge](../hypotheses/traced-predicting-new-examples.md#a-judge-trained-on-first-errors-fails-on-competing-solutions) | `d28cs-results.json` | `d28csgrid.py`, `d28csdata.py`, `d28csjudge.py` |
| [Which errors enter the comparison](../hypotheses/traced-predicting-new-examples.md#first-errors-teach-a-preference-for-later-answers) | `d28ct-results.json`, `d28cs-results.json` | `d28ctgrid.py` |
| [Record constant computations online](../hypotheses/traced-optimizing-inventions.md#remembering-constant-computations-preserves-the-solutions) | `d28cu-results.json` | `d28cugrid.py`, `d28cucreate.py`, `d28cufold.hpp`, `d28cucheck.cpp` |
| [Reuse whole loops across callers](../hypotheses/traced-selective-reuse.md#whole-loops-transfer-across-actions-more-easily-than-time) | `d28cv-results.json` | `d28cvgrid.py`, `d28cvcreate.py`, `d28cvloop.hpp`, `d28cvcheck.cpp` |
| [Combine exact shortcuts](../hypotheses/traced-selective-reuse.md#the-two-shortcuts-add-up-to-a-small-saving) | `d28cw-results.json` | `d28cwgrid.py`, `d28cwcreate.py`, `d28cwcheck.cpp` |
| [Infer grouping-independent order from programs](../hypotheses/traced-learning-orders.md#pairwise-order-recovers-more-programs-on-both-machines) | `d28cx-frozen.json`, `d28cx-results.json` | `d28cxgrid.py`, `d28cxlaw.py`, `d28cxproof.py` |
| [Can fixed order explain the gains?](../hypotheses/traced-learning-orders.md#equal-answers-can-hide-different-priorities) | `d28cy-results.json`, `d28cy-frozen.json` | `d28cygrid.py`, `d28cylib.py` |
| [Learn a priority that can be hidden by the answer](../hypotheses/traced-learning-orders.md#hidden-priorities-distinguish-two-ways-to-return-false) | `d28cz-results.json`, `d28cz-frozen.json` | `d28czgrid.py`, `d28czlaw.py`, `d28cztoy.py` |
| [Insert into a hidden priority](../hypotheses/traced-learning-orders.md#binary-insertion-leaves-no-saving-on-the-text-procedures) | `d28da-results.json`, `d28dav-results.json` | `d28dainsert.py`, `d28dacheck.py`, `d28dagrid.py`, `d28daheld.py` |
| [Ask about several comparisons at once](../hypotheses/traced-learning-orders.md#a-group-question-helps-most-where-pairs-cannot-save-work) | `d28db-results.json`, `d28db-actual.json` | `d28dbprogram.py`, `d28dbstudies.py`, `d28dbgrid.py` |
| [Select the kind of question by sampling](../hypotheses/traced-learning-orders.md#early-comparisons-reveal-when-to-ask-about-a-group) | `d28dc-results.json` | `d28dcgrid.py` |
| [Live priority timing](../hypotheses/traced-learning-orders.md#choosing-questions-beats-a-batch-on-text) | `d28dd-results.json` | `d28ddgrid.py`, `d28ddcell.py` |
| [Using the learned priority](../hypotheses/traced-learning-orders.md#learning-pays-for-repeated-prefix-requests) | `d28de-results.json` | `d28degrid.py`, `d28decell.py` |
| [Detecting a priority](../hypotheses/traced-learning-orders.md#random-validation-confuses-counting-with-presence) | `d28df-frozen.json`, `d28df-results.json` | `d28dfgrid.py`, `d28dflaw.py` |
| [In-place learning from partial matches](../hypotheses/traced-learning-from-partial-solutions.md#in-place-feedback-changes-few-answers) | `d28dg-results.json`, `d28dgverify-results.json` | `d28dggrid.py`, `d28dgsched.py`, `d28dgdriver.py`, `d28dgadapt.hpp` |
| [Repair potential](../hypotheses/traced-learning-from-partial-solutions.md#the-chart-already-contains-useful-repairs) | `d28dh-frozen.json`, `d28dh-results.json` | `d28dhgrid.py`, `d28dhnative.hpp`, `d28dhdriver.py`, `d28dhaudit.py` |
| [Budgeted repair](../hypotheses/traced-learning-from-partial-solutions.md#strict-repair-wins-the-short-tune-screen) | `d28di-results.json` | `d28digrid.py`, `d28didriver.py`, `d28dinative.hpp`, `d28dilive.py` |
| [Repair after excluding training sources](../hypotheses/traced-learning-from-partial-solutions.md#repair-transfers-to-excluded-sources-within-a-narrow-cost-margin) | `d28dj-frozen.json`, `d28dj-results.json`, `d28dj-diag.json` | `d28djgrid.py`, `d28djdiag.py` |
| [Public repair](../hypotheses/traced-learning-from-partial-solutions.md#the-repair-command-reproduces-the-source-comparison) | `d28dk-results.json`, `d28dk-frozen.json` | `d28dkgrid.py` |
| [Dev repair](../hypotheses/traced-learning-from-partial-solutions.md#the-solve-gain-on-dev-is-uncertain) | `d28dl-results.json`, `d28dl-frozen.json` | `d28dlgrid.py` |
| [Remembering failed edits](../hypotheses/traced-learning-from-partial-solutions.md#many-edits-repeat-a-failure-but-few-repeat-costly-work) | `d28dm-results.json` | `d28dmgrid.py`, `d28dmnative.hpp` |
| [Paired lessons](../hypotheses/traced-predicting-new-examples.md#a-lesson-from-two-good-programs-fails-on-real-disagreements) | `d28dn-results.json` | `d28dnlearn.py`, `d28dngrid.py` |
| [One distinguishing example](../hypotheses/traced-predicting-new-examples.md#one-distinguishing-observation-changes-the-prediction) | `d28do-results.json` | `d28dogrid.py` |
| [Intermediate prediction](../hypotheses/traced-predicting-new-examples.md#prediction-recognizes-an-intermediate-result) | `d28dp-results.json`, `vr1-value.json` | `d28dpgrid.py` |
| [Fresh intermediate results](../hypotheses/traced-predicting-new-examples.md#prediction-works-on-new-search-traces-but-order-also-predicts-use) | `d28dq-checked.json`, `d28dq-scores.json`, `d28dq-results.json` | `d28dqgrid.py`, `d28dqprep.py`, `d28dqscores.py`, `d28dqreport.py` |
| [Discovery order](../hypotheses/traced-predicting-new-examples.md#the-predictor-survives-balancing-but-a-compact-imitation-loses-the-gain) | `d28dr-results.json` | `d28drbase.py`, `d28drfit.py`, `d28drgrid.py` |
| [Matching examples](../hypotheses/traced-predicting-new-examples.md#the-question-alone-teaches-a-competitive-matcher) | `d28ds-results.json` | `d28dsgrid.py`, `d28dsfit.py` |
| [Table growth](../hypotheses/traced-learning-table-growth.md#growing-the-tables-takes-too-little-of-the-job) | `d28dt-data.json`, `d28dt-results.json` | `d28dtgrid.py`, `d28dtplan.py` |
| [Weighting by agreement](../hypotheses/traced-helpful-gradients.md#equal-weights-predict-actions-better) | `d28du-results.json` | `d28dugrid.py`, `d28duprep.py`, `d28dufit.py` |
| [Continuing after rejection](../hypotheses/traced-revising-practice.md#continuing-through-an-error-solves-more-practice-problems) | `d28dv-results.json` | `d28dvsplit.py`, `d28dvdriver.py`, `d28dvlive.py` |
| [Reusing a counterexample](../hypotheses/traced-revising-practice.md#most-corrections-fit-in-two-calls-if-the-teacher-explains-an-error) | `d28dw-results.json` | `d28dwgrid.py` |
| [Timing both participants](../hypotheses/traced-revising-practice.md#the-two-call-gain-survives-live-search) | `d28dx-results.json` | `d28dxgrid.py`, `d28dxlive.py` |
| [Retry after learning](../hypotheses/traced-revising-practice.md#waiting-until-after-learning-clears-the-tune-screen) | `d28dy-results.json` | `d28dygrid.py`, `d28dytrain.py`, `d28dylive.py` |
| [Pay for practice retries](../hypotheses/traced-revising-practice.md#a-second-pass-does-not-beat-spending-the-time-on-new-problems) | `d28dz-results.json`, `d28dz-frozen.json` | `d28dzgrid.py`, `d28dzcore.py`, `d28dzread.py` |
| [Forecasts after an unsuccessful prefix](../hypotheses/traced-pricing-remaining-work.md#a-later-forecast-helps-only-after-the-early-guesses-fail) | `d28tail-results.json` | `d28tailgrid.py`, `d28tailfit.py` |
| [Repeat cheaper three-stage training](../hypotheses/traced-revising-practice.md#the-same-grades-with-faster-verification-and-fitting) | `d28ea-frozen.json`, `d28ea-results.json` | `d28eagrid.py`, `d28dzcore.py` |
| [Sharing practice after cheaper verification and fitting](../hypotheses/traced-reusing-answers.md#the-new-fit-puts-sharing-near-the-cutoff) | `d28eg-results.json` | `d28eggrid.py` |
| [Spend the savings from cheaper three-stage learning](../hypotheses/traced-revising-practice.md#what-faster-training-buys-on-traced-dev) | `d28eb-frozen.json`, `d28eb-results.json`, `d28ebr-results.json` | `d28ebreuse.py`, `d28ebgrid.py`, `d28dytrain.py`, `d28dzcore.py` |
| [Late price adjustment](../hypotheses/traced-pricing-remaining-work.md#better-late-predictions-did-not-buy-solves) and [old solutions at current prices](../hypotheses/traced-pricing-remaining-work.md#repricing-old-programs-helps-predict-a-different-search) | `d28ec-frozen.json`, `d28ec-results.json`, `d28ei-results.json` | `d28ecgrid.py`, `d28ecdriver.py`, `d28eigrid.py` |
| [Where the late prediction gains arise](../hypotheses/traced-pricing-remaining-work.md#the-forecast-mostly-helps-on-questions-already-solved) | `d28ej-results.json` | `d28ejgrid.py` |
| [Generate tests by comparing replacements](../hypotheses/traced-testing-replacements.md#competing-models-expose-counting-errors-but-share-a-blind-spot) | `d28ed-frozen.json`, `d28ed-results.json` | `d28edgrid.py`, `d28edlaw.py` |
| [Start learning before practice ends](../hypotheses/traced-learning-before-finishing-practice.md#using-the-first-lessons-saves-attempts-on-the-remaining-questions) | `d28ee-frozen.json`, `d28ee-results.json` | `d28eegrid.py`, `d28eefit.py` |
| [Which computations travel to unfamiliar trees](../hypotheses/traced-choosing-composable-functions.md#varied-arguments-predict-reuse-on-unfamiliar-programs) | `d28ef-results.json` | `d28eflib.py`, `d28efgrid.py` |
| [Learn changes to previous answers](../hypotheses/traced-learning-to-read-answers.md#predicting-increments-recovers-more-text-routines) | `d28eh-frozen.json`, `d28eh-results.json` | `d28ehfix.py`, `d28ehexpr.py` |
| [Deploy libraries that reward different arguments](../hypotheses/traced-choosing-composable-functions.md#extra-compression-mainly-helped-where-both-policies-succeeded) | `d28el-results.json`, `d28el-where.json` | `d28elgrid.py`, `d28elwhy.py` |
| [Charge the early fit and evaluate on excluded sources](../hypotheses/traced-learning-before-finishing-practice.md#an-intermediate-fit-saves-attempts-but-takes-longer) | `d28em-screen.json`, `d28em-where.json` | `d28emteach.py`, `d28emfix.py`, `d28emverify.py`, `d28emwhy.py` |
| [Identify replacements on varied lengths](../hypotheses/traced-testing-replacements.md#vary-lengths-and-repeat-inputs-with-uncommon-responses) | `d28ek-frozen.json`, `d28ek-results.json` | `d28ekgrid.py`, `d28eklaw.py` |
| [Compare local and background domains](../hypotheses/traced-behavioural-evidence.md#the-local-domain-seldom-distinguishes-competing-answers) | `d28eo-frozen.json`, `d28eo-results.json` | `d28eodom.py`, `d28eogrid.py` |
| [Time replacements on the full inventory](../hypotheses/traced-testing-replacements.md#learning-a-replacement-pays-on-repeated-prefixes) | `d28en-results.json` | `d28enlaw.py`, `d28encell.py`, `d28engrid.py` |
| [Test both orders and repetitions](../hypotheses/traced-testing-replacements.md#asking-about-both-orders-fixes-the-text-error) | `d28ep-results.json`, `d28ep-frozen.json` | `d28eplaw.py`, `d28epwitness.py`, `d28epgrid.py` |
| [Learn a sequence from preceding outputs](../hypotheses/traced-learning-a-recurrence.md#extra-answers-ignored-the-previous-state) | `d28eq-frozen.json`, `d28eq-results.json`, `d28eq-where.json` | `d28eqloop.py`, `d28eqgrid.py`, `d28eqwhy.py` |
| [Reserve 10% for an inferred question](../hypotheses/traced-solving-inferred-questions.md#a-small-reserve-pays-on-excluded-sources) | `d28es-screen.json`, `d28et-results.json`, `d28eta-sensitivity.json` | `d28esgrid.py`, `d28etgrid.py`, `d28etaudit.py` at `1a0a117c` |
| [Indexed reserve on dev](../hypotheses/traced-solving-inferred-questions.md#the-dev-gain-from-a-second-question-is-uncertain) | `d28euc-checked.json`, `d28eu-results.json` | `d28eucheck.py`, `d28eugrid.py` |
| [Identifying replacements on new programs](../hypotheses/traced-testing-replacements.md#new-programs-allow-fewer-replacements) | `d28er-inventory.json`, `d28er-results.json`, `d28erw-detail.json` | `d28ercollect.py`, `d28ergrid.py`, `d28erfull.py` |
| [Cost on new programs](../hypotheses/traced-testing-replacements.md#the-saving-transfers-when-every-prefix-matters) | `d28ev-results.json` | `d28evcell.py`, `d28evgrid.py`, `d28eplaw.py` |
| [Choosing a solution by execution cost](../hypotheses/traced-regularizing-by-computation.md#faster-explanations-can-lose-correct-answers) | `d28ey-results.json`, `d28ey-detail.json` | `d28eygrid.py`, `d28eyscore.py`, `d28eydetail.py` |
| [Replacing programs with shared input conversion](../hypotheses/traced-testing-replacements.md#shared-inputs-narrow-the-gain) | `d28ex-results.json` | `d28excell.py`, `d28exgrid.py`, `lmpbatch.py` |
| [Inferring components separately](../hypotheses/traced-factorizing-answers.md#fixed-components-help-more-on-tune-than-on-excluded-sources) | `d28ez-frozen.json`, `d28ez-grades.json`, `d28ez-results.json` | `d28ezparts.py`, `d28ezgrid.py`, `d28ezsum.py` |
| [Learning a condition from disagreements](../hypotheses/traced-combining-partial-solutions.md#label-only-the-choices-that-matter) | `d28ew-results.json` | `d28ewgrid.py`, `d28ewsum.py` |
| [Learning from repeated items](../hypotheses/traced-testing-replacements.md#learning-the-response-to-a-repeat-has-little-reach) | `d28fa-results.json` | `d28fagrid.py`, `d28fasum.py` |
| [Conditional search](../hypotheses/traced-combining-partial-solutions.md#conditional-search-falls-just-short-at-covered-cost) and [choosing a repair](../hypotheses/traced-combining-partial-solutions.md#confidence-on-whole-answers-misses-useful-repairs) | `d28fbw-results.json`, `d28fc-results.json` | `d28fbgrid.py`, `d28fcgrid.py`, `d28fcsum.py` |
| [Using prior programs to divide a question](../hypotheses/traced-combining-partial-solutions.md#new-splits-rarely-produce-new-answers) | `d28fd-results.json` | `d28fdgrid.py`, `d28fdsum.py` |
| [Learning a loop from totals](../hypotheses/traced-learning-from-totals.md#a-sum-of-squared-differences-is-recoverable-but-rare) | `d28fe-results.json` | `d28fecreate.py`, `d28fetotals.py`, `d28fegrid.py`, `d28fesum.py` |
| [Where more compute could change an answer](../hypotheses/traced-where-search-can-help.md#errors-arrive-early-and-blanks-cost-the-most-per-request) | `d28ff-results.json` | `d28ffgrid.py`, `d28ffsum.py` |
| [An earlier answer from the original solver](../hypotheses/traced-where-search-can-help.md#most-available-repairs-arrive-too-late) | `d28fg-results.json` | `d28fgfix.py` |
| [Learning hidden boundaries](../hypotheses/traced-learning-from-totals.md#no-recovered-answer-needs-a-hidden-boundary) | `d28fh-results.json` | `d28fhcreate.py`, `d28fhemit.py`, `d28fhgrid.py`, `d28fhsum.py` |
| [Recognizing operations by their effects](../hypotheses/traced-recognizing-computations.md#the-individual-operations-are-predictable) | `d28fi-results.json` | `d28figrid.py` |
| [Learning from unnamed steps](../hypotheses/traced-recognizing-computations.md#simple-frequencies-transfer-more-of-the-search-order) | `d28fj-results.json` | `d28fjobserve.py`, `d28fjchecked.py` |
| [Solving after observing changes](../hypotheses/traced-recognizing-computations.md#unnamed-demonstrations-can-teach-the-search-order) | `d28fk-results.json`, `d28fk-bills.json` | `d28fklesson.py`, `d28fkgrid.py`, `d28fksum.py` |
| [Learning from other questions](../hypotheses/traced-recognizing-computations.md#other-goals-predict-the-ending-better-than-the-whole-solution) | `d28fl-frozen.json`, `d28fl-results.json` | `d28flsearch.py`, `d28flsum.py` |
| [Search with one-step lessons](../hypotheses/traced-recognizing-computations.md#one-step-lessons-help-short-search-at-equal-attempts) | `d28fm-results.json` | `d28fmgrid.py` |
| [Sharing an earlier answer](../hypotheses/traced-reusing-answers.md#sharing-an-earlier-answer-repairs-more-than-it-breaks) | `d28fn-frozen.json`, `d28fn-checked.json`, `d28fn-results.json` | `d28fnshare.py`, `d28fngrid.py` |
| [One-step lessons at full cost](../hypotheses/traced-recognizing-computations.md#fixed-search-can-match-the-learner-for-less) | `d28fo-results.json`, `d28fo-timing.json` | `d28fogrid.py`, `d28fofit.py`, `d28fomatch.py`, `d28fofast.cpp` |
| [Sharing at covered cost](../hypotheses/traced-reusing-answers.md#earlier-answers-also-help-at-covered-cost) | `d28fpb-results.json`, `d28fpc-results.json` | `d28fpclock.py`, `d28fpserve.py`, `d28fpconf.py` |
| [Sharing on dev](../hypotheses/traced-reusing-answers.md#sharing-misses-the-target-on-traced-dev) | `d28fqc-checked.json`, `d28fq-frozen.json`, `d28fq-results.json` | `d28fqcheck.py`, `d28fqgrid.py`, `d28fqreview.py` |
| [Independent goals on typed lists](../hypotheses/traced-reusing-answers.md#matching-inputs-alone-does-little-on-typed-lists) | `d28fr-frozen.json`, `d28fr-results.json` | `d28frpairs.py`, `d28frsum.py` |
| [Group tests for input positions](../hypotheses/traced-learning-positions.md#position-tests-recover-more-sequence-programs) | `d28fs-frozen.json`, `d28fs-results.json` | `d28fsposition.py`, `d28fslearn.py`, `d28fscheck.py` |
| [Learning the output loop](../hypotheses/traced-learning-positions.md#short-examples-can-teach-longer-layouts) | `d28ft-frozen.json`, `d28ft-results.json` | `d28ftloop.py`, `d28ftfit.py`, `d28ftscore.py` |
| [Moving items on visible pairs](../hypotheses/traced-solving-inferred-questions.md#moving-items-rarely-explains-another-blank) | `d28fv-frozen.json`, `d28fv-results.json` | `d28fvgrid.py` |
| [Paying for loop discovery](../hypotheses/traced-learning-positions.md#learning-the-loop-pays-on-repeated-stack-prefixes) | `d28fu-results.json`, `d28fu.log` | `d28fucell.py`, `d28fugrid.py` |
| [Singleton vs loop and refusals](../hypotheses/traced-learning-positions.md#singletons-preserve-the-behavior-on-both-collections) | `d28fw-results.json`, `d28fx-results.json`, `d28fx-checked.json` | `d28fwgrid.py`, `d28fwverify.py`, `d28fxgrid.py`, `d28fxcheck.py` |
| [Executable loops from short probes](../hypotheses/traced-learning-positions.md#separating-movement-and-computation-recovers-more-code) | `d28fy-frozen.json`, `d28fy-results.json` | `d28fyfit.py`, `d28fyscore.py` |
| [Measuring candidate implementations](../hypotheses/traced-learning-positions.md#a-cost-check-removes-the-expensive-replacements) | `d28fz-frozen.json`, `d28fz-results.json` | `d28fzfit.py`, `d28fzscore.py` |
| [Transferring calls across tables](../hypotheses/traced-reusing-answers.md#matching-fewer-columns-adds-little-on-excluded-sources) | `d28gb-frozen.json`, `d28gb-checked.json`, `d28gb-results.json` | `d28gbgrid.py`, `d28gbmap.py` |
| [Paying for executable replacements](../hypotheses/traced-learning-positions.md#faster-emitted-programs-do-not-pay-for-discovery) | `d28ga-results.json`, `d28ga.log` | `d28gagrid.py`, `d28gacell.py`, `d28gabank.py`, `d28gasrc.cpp` |
| [Scoring both sides of an intermediate value](../hypotheses/traced-explaining-intermediates.md#scoring-each-part-separately-changes-the-answer-more-often-than-the-outcome) | `d28gc-results.json` | `d28gcgrid.py`, `d28gcscore.py` |
| [How chosen examples expose likely mistakes](../hypotheses/traced-teaching-intent.md#original-examples-rarely-look-more-deliberate-than-their-neighbors) | `d28gd-results.json` | `d28gdgrid.py`, `d28gdscore.py` |
| [Inferring a teacher’s intended program](../hypotheses/traced-teaching-intent.md#some-teaching-intent-transfers-without-sharing-the-same-mistakes) | `d28ge-results.json` | `d28gegrid.py` |
| [Scaling the cost of a call by the request](../hypotheses/traced-pricing-execution.md#scaling-a-call-limit-by-the-request-misses-expensive-solutions) | `d28gf-learn.json`, `d28gf-results.json` | `d28gflearn.py`, `d28gffix.py`, `d28gfgrid.py` |
| [Fitting a final transformation to existing results](../hypotheses/traced-finding-an-output-transformation.md#most-of-the-gain-in-changing-units-is-available-from-raw-inputs) | `d28gg-archive.json`, `d28gg-results.json` | `d28ggcollect.py`, `d28ggreplay.py`, `d28ggscore.py` |
| [Fitting two results using proportional remainders](../hypotheses/traced-finding-an-output-transformation.md#combining-columns-finds-correct-answers-and-more-mistakes) | `d28gh-results.json` | `d28ghfit.py`, `d28ghgrid.py`, `d28ghscore.py` |
| [Distinguishing reliable combinations](../hypotheses/traced-finding-an-output-transformation.md#limiting-the-price-of-a-pair-works-as-well-as-refitting-without-each-example) | `d28gi-results.json` | `d28gigrid.py`, `d28giscore.py` |
| [Charge for fitting final formulas](../hypotheses/traced-finding-an-output-transformation.md#a-cheap-final-formula-beats-longer-search-on-excluded-sources) | `d28gj-results.json`, `d28gjx2-results.json` | `d28gjgrid.py`, `d28gjx2diff.py` |
| [Verify sparse formulas on reused dev](../hypotheses/traced-finding-an-output-transformation.md#the-formula-adds-half-a-point-on-reused-traced-dev-with-an-uncertain-gain) | `d28gk-results.json` | `d28gkgrid.py` |
| [Check if a formula can repair an existing answer](../hypotheses/traced-finding-an-output-transformation.md#keep-existing-answers-when-a-simple-formula-also-fits) | `d28gl-results.json`, `d28gl-archive.json` | `d28glcollect.py`, `d28glrun.py` |
| [Replay the public final fit](../hypotheses/traced-finding-an-output-transformation.md#public-replay-and-the-cost-of-five-percent-more-search) | `d28gm-results.json`, `d28gmx2-results.json` | `d28gmgrid.py`, `d28gmdiff.py` |
| [Separate learning from the final formula](../hypotheses/traced-finding-an-output-transformation.md#most-early-gains-move-into-the-search-itself) | `d28gn-results.json` | `d28gnlive.py`, `d28gnscore.py` |
| [More search in place of learning](../hypotheses/traced-finding-an-output-transformation.md#learning-beats-spending-the-training-cost-on-search) | `d28go-results.json` | `d28gogrid.py` |
| [Explain new functions using earlier ones](../hypotheses/traced-keeping-new-functions.md#a-learner-can-reconstruct-two-fifths-of-the-incoming-functions) | `d28gp-results.json`, `d28gp-sizes.json` | `d28gprun.py`, `d28gpcost.py` |
| [Learning or longer search on reused dev](../hypotheses/traced-finding-an-output-transformation.md#prices-alone-tie-the-full-learner-on-reused-dev) | `d28gq-results.json`, `d28gq-pairs.json` | `d28gqgrid.py`, `d28gqpairs.py` |
| [Remove predictable calls](../hypotheses/traced-keeping-new-functions.md#predictable-functions-still-deserve-shortcuts) | `d28gr-results.json` | `d28grgrid.py` |
| [Training labels beyond the callable set](../hypotheses/traced-training-with-extra-functions.md#half-the-calls-and-all-the-training-labels-pass-the-screen) | `d28gs-results.json` | `d28gsgrid.py` |
| [Choose a shared basis of program answers](../hypotheses/traced-sparse-sets-of-answers.md#two-features-save-more-calls-than-a-better-order) | `d28gu-results.json` | `d28guverify.py` |
| [Charge for all labels while limiting calls](../hypotheses/traced-training-with-extra-functions.md#the-smaller-menu-leads-at-covered-cost-with-an-uncertain-gain) | `d28gt-results.json` | `d28gtgrid.py` |
| [Bound skips by the rank of the learned equations](../hypotheses/traced-sparse-sets-of-answers.md#every-library-reaches-the-rank-bound) | `d28gw-results.json` | `d28gwbound.py` |
| [Price teacher calls by VM fuel](../hypotheses/traced-sparse-sets-of-answers.md#most-of-the-skipped-calls-were-cheap) | `d28gx-results.json` | `d28gxcheck.py`, `d28gxrank.py` |
| [Separate the cost of adding a step](../hypotheses/traced-training-with-extra-functions.md#a-fee-from-typical-program-length-beats-the-joint-end-label-on-the-smaller-library) | `d28gv-results.json` | `d28gvgrid.py` |
| [Preset vs empirical length fee](../hypotheses/traced-training-with-extra-functions.md#the-length-fee-ties-a-preset-on-training-tune) | `d28gy-source-results.json`, `d28gy-groups.json` | `d28gygrid.py`, `d28gycorrect.py`, `d28gygroups.py` |
| [Work on one argument](../hypotheses/traced-staging-calculations.md#a-repeated-argument-is-rarely-enough) | `d28gz-results.json` | `d28gzgrid.py`, `d28gzstage.hpp` |
| [Matching the remaining calculation](../hypotheses/traced-staging-calculations.md#full-states-meet-too-late-to-save-much-work) | `d28ha-results.json` | `d28hagrid.py`, `d28hastage.hpp` |
| [Three-feature matching](../hypotheses/traced-finding-an-output-transformation.md#a-third-feature-mostly-adds-wrong-answers) | `d28hb-results.json` | `d28hbgrid.py`, `d28hbfit.py`, `d28hbscore.py` |
| [Features from forecasts](../hypotheses/traced-learning-from-activations.md#more-accurate-search-at-the-longer-limit-despite-worse-action-predictions) | `d28hc-features.json`, `d28hc-results.json` | `d28hcgrid.py`, `d28hclayer.py` |
| [Transfer of forecast features](../hypotheses/traced-learning-from-activations.md#keeping-the-linear-part-loses-the-tune-advantage) | `d28hd-results.json` | `d28hdgrid.py`, `d28hdctrl.py` |
| [Calibrating without each label](../hypotheses/traced-learning-to-calibrate.md#removing-the-label-recovers-part-of-the-gap) | `d28he-results.json` | `d28hecal.py`, `d28hegrid.py`, `d28hefix.py` |
| [Shrinkage by action frequency](../hypotheses/traced-learning-to-calibrate.md#accounting-for-action-frequency-closes-little-of-the-gap) | `d28hf-results.json` | `d28hfgrid.py`, `d28hfridge.py` |
| [Counts during verified practice](../hypotheses/traced-learning-while-practising.md#counting-by-type-helps-in-practice-but-does-not-cut-time) | `d28hg-results.json` | `d28hggrid.py`, `d28hgread.py` |
| [Shorter practice with counts](../hypotheses/traced-learning-while-practising.md#shorter-practice-ties-with-and-without-updates) | `d28hh-results.json` | `d28hhread.py` |
| [Learn a state from future edits](../hypotheses/traced-learning-changes-of-state.md#changing-the-state-recovers-more-programs) | `d28hi-frozen.json`, `d28hi-results.json` | `d28higrid.py`, `d28himachine.py` |
| [Use varied lengths to test the state](../hypotheses/traced-learning-changes-of-state.md#a-short-test-exposes-a-wrong-text-machine) | `d28hj-frozen.json`, `d28hj-results.json` | `d28hjgrid.py`, `d28hjmethod.py` |
| [Pay for state discovery](../hypotheses/traced-learning-changes-of-state.md#learning-the-state-costs-most-of-what-it-saves) | `d28hk-results.json`, `d28hk-rent.json` | `d28hkgrid.py`, `d28hksumm.py` |
| [Certify when a state budget is too small](../hypotheses/traced-learning-changes-of-state.md#the-smaller-problem-can-certify-that-learning-will-fail) | `d28hl-frozen.json`, `d28hl-results.json` | `d28hlgrid.py`, `d28hlcert.py` |
| [Time the proof on a small alphabet](../hypotheses/traced-learning-changes-of-state.md#a-small-alphabet-halves-discovery-time) | `d28hm-results.json` | `d28hmgrid.py`, `d28hmcell.py` |
| [Repeat an input before a test](../hypotheses/traced-learning-changes-of-state.md#a-test-after-repetition-reveals-the-missing-state) | `d28hn-results.json`, `d28hn-diagnosis.json` | `d28hngrid.py`, `d28hndiag.py` |
| [Replay the public edit learner](../hypotheses/traced-learning-changes-of-state.md#the-public-learner-reproduces-the-machines) | `d28ho-results.json` | `d28hogrid.py` |
| [Programs for unseen integer inputs](../hypotheses/traced-programming-state-transitions.md#learning-the-state-is-easier-than-writing-the-update) | `d28hp-frozen.json`, `d28hp-results.json` | `d28hpmethod.py`, `d28hpgrid.py` |
| [Cycles in the learned updates](../hypotheses/traced-programming-state-transitions.md#learning-a-cycle-in-how-the-updates-change) | `d28hq-frozen.json`, `d28hq-results.json` | `d28hqseq.py`, `d28hqgrid.py` |
| [Checking cycles beyond the training magnitudes](../hypotheses/traced-programming-state-transitions.md#longer-confirmation-loses-correct-programs) | `d28hr-frozen.json`, `d28hr-results.json`, `d28hr-witness.json` | `d28hrrules.py`, `d28hrfix.py`, `d28hrtrace.py` |
| [Jump directly to unseen integer inputs](../hypotheses/traced-programming-state-transitions.md#direct-jumps-reproduce-the-learned-cycles) | `d28hs-results.json` | `d28hsreplay.py` |
| [Sparse evidence for cycles](../hypotheses/traced-finding-an-output-transformation.md#sparse-examples-give-little-evidence-for-a-cycle) | `d28ht-frozen.json`, `d28ht-checked.json`, `d28ht-results.json` | `d28htunits.py`, `d28htfix.py`, `d28htscore.py` |
| [Learn a preference by restoring examples](../hypotheses/traced-behavioural-evidence.md#hiding-examples-teaches-a-preference-that-loses-on-ordinary-questions) | `d28hu-mine.json`, `d28hu-frozen.json`, `d28hu-results.json` | `d28humine.py`, `d28hufit.py`, `d28huscore.py` |
| [Change only the prices in short search](../hypotheses/traced-behavioural-evidence.md#learned-prices-and-a-final-preference-can-help-together) | `d28hv-frozen.json`, `d28hv-checked.json`, `d28hv-results.json` | `d28hvgrid.py`, `d28hvscore.py` |
| [Pay for ranking alternatives at deployment](../hypotheses/traced-behavioural-evidence.md#a-larger-first-search-wins-at-lower-cost) | `d28hw-times.json`, `d28hw-checked.json`, `d28hw-results.json` | `d28hwcell.py`, `d28hwruns.py`, `d28hwscore.py` |
| [When two inputs can share an answer](../hypotheses/traced-learning-cache-keys.md#earlier-answers-let-different-inputs-share-more-work) | `d28hx-frozen.json`, `d28hx-results.json` | `d28hxplan.py`, `d28hxgrid.py` |
| [Checking proposed cache keys](../hypotheses/traced-learning-cache-keys.md#checking-a-learned-key-can-cost-more-than-it-saves) | `d28hy-results.json`, `d28hy-diagnostic.json` | `d28hygrid.py`, `d28hypool.py`, `d28hydetail.py` |
| [Predicting the work after a cache hit](../hypotheses/traced-learning-cache-keys.md#a-learned-difference-predicts-the-remaining-work) | `d28hz-results.json`, `d28hz-witness.json` | `d28hzgrid.py`, `d28hzfit.py`, `d28hzwitness.py` |
| [Availability of learned keys in search](../hypotheses/traced-learning-cache-keys.md#few-learned-keys-arrive-in-time-to-help-search) | `d28ia-results.json` | `d28iafix.py`, `d28iabuild.py`, `d28iafixed.hpp` |
| [Learning only the unexplained part](../hypotheses/traced-learning-a-residual.md#a-single-correction-rarely-recovers-a-missing-answer) | `d28ib-results.json` | `d28ibgrid.py`, `d28ibunits.py`, `d28ibscore.py` |
| [Using all guesses to price verified ones](../hypotheses/traced-learning-from-plausibility.md#guidance-loses-at-the-shorter-budget) | `d28ic-results.json` | `d28icgrid.py`, `d28icfit.py` |
| [Learning coupled choices](../hypotheses/traced-learning-coupled-choices.md#a-hidden-value-still-lets-an-answer-teach-two-choices) | `d28id-matches.json`, `d28id-results.json` | `d28idteach.py`, `d28idmatch.py`, `d28idcredit.py`, `d28idlearn.py`, `d28idscore.py` |
| [Synthesis after paired demonstrations](../hypotheses/traced-learning-coupled-choices.md#most-of-the-solve-gain-survives-hiding-the-middle-value) | `d28ie-results.json` | `d28iegrid.py` |
| [Credit through a whole program](../hypotheses/traced-learning-coupled-choices.md#most-of-the-prediction-gain-survives-hiding-every-intermediate-value) | `d28if-results.json` | `d28ifgrid.py`, `d28iftree.cpp`, `d28ifcredit.py`, `d28ifverify.py`, `d28ifscore.py` |
| [Check each example against the surviving programs](../hypotheses/traced-learning-coupled-choices.md#each-example-makes-the-next-cheaper-to-check) | `d28ig-results.json` | `d28iggrid.py`, `d28igscore.py` |
| [Teach the solver with a typed tree and external examples](../hypotheses/traced-learning-coupled-choices.md#almost-the-whole-solve-gain-survives-hiding-the-computation) | `d28ih-bills.json`, `d28ih-results.json` | `d28ihgrid.py`, `d28ihscore.py` |
| [Learn shared operations from ambiguous calls](../hypotheses/traced-learning-shared-choices.md#ambiguous-calls-together-recover-whole-programs) | `d28ii-frozen.json`, `d28ii-results.json` | `d28iigrid.py` |
| [Use earlier calls to avoid repeated inference](../hypotheses/traced-learning-shared-choices.md#earlier-calls-remove-nearly-all-of-the-matching-work) | `d28ij-frozen.json`, `d28ij-results.json` | `d28ijgrid.py`, `d28ijscore.py` |
| [Forget a caller after all combinations work](../hypotheses/traced-learning-shared-choices.md#forget-callers-that-admit-all-remaining-choices) | `d28ik-frozen.json`, `d28ik-results.json` | `d28ikgrid.py`, `d28ikscore.py` |
| [Check the reusable learner](../hypotheses/traced-learning-shared-choices.md#reusable-python-learner) | `d28il-results.json` | `d28ilbounded.py`, `d28ilprobe.py`, `d28ilconfirm.py` |
| [Synthesize after recovering anonymous calls](../hypotheses/traced-learning-shared-choices.md#recovered-functions-can-teach-a-solver-without-hints-at-deployment) | `d28im-bills.json`, `d28im-results.json` | `d28imgrid.py`, `d28imscore.py` |
| [Check more examples only for unresolved choices](../hypotheses/traced-learning-shared-choices.md#more-examples-help-recovery-more-than-synthesis) | `d28in-bills.json`, `d28in-results.json` | `d28ingrid.py`, `d28inscore.py` |
| [Which calls take time](../hypotheses/traced-specializing-execution.md#the-expensive-operations-change-after-practice) | `d28io-frozen.json`, `d28io-results.json` | `d28iogrid.py`, `d28iocreate.py` |
| [Pay for expensive exploration during practice](../hypotheses/traced-learning-while-practising.md#both-combined-rules-retain-the-tune-score) | `d28ip-frozen.json`, `d28ip-results.json` | `d28ipgrid.py`, `d28ipread.py` |
| [Retain final answers while changing implementations](../hypotheses/traced-optimizing-whole-programs.md#the-extra-freedom-buys-little-and-changes-answers) | `d28ir-frozen.json`, `d28ir-results.json` | `d28irfix.py`, `d28irchoose.py`, `d28irreport.py` |
| [Spend exploration savings on excluded sources](../hypotheses/traced-learning-while-practising.md#learning-the-cost-buys-more-search-with-an-uncertain-solve-gain) | `d28iq-frozen.json`, `d28iq-results.json` | `d28iqgrid.py`, `d28iqscore.py` |
| [Price a whole attempt](../hypotheses/traced-pricing-whole-attempts.md#charging-for-the-rest-of-the-solution-recovers-long-answers) | `d28is-frozen.json`, `d28is-results.json`, `d28is-grader.json` | `d28isgrid.py`, `d28isread.py`, `d28isgrade.py` |
| [Lists used for one number](../hypotheses/traced-learning-to-skip-intermediates.md#lists-used-for-one-number-account-for-substantial-work) | `d28it-results.json` | `d28itgrid.py` |
| [Learning shortcuts for lists](../hypotheses/traced-learning-to-skip-intermediates.md#new-pairings-help-but-one-rule-accounts-for-the-ordinary-saving) | `d28iu-results.json` | `d28iufit.py`, `d28iucheck.py` |
| [Delaying groups of calls](../hypotheses/traced-delaying-families-of-calls.md#charging-for-proposals-before-executing-them-saves-work) | `d28iv-results.json` | `d28ivgrid.py` |
| [Sampling deep practice](../hypotheses/traced-sampling-deep-practice.md#inverse-weighting-helps-on-late-problems-and-hurts-the-full-policy) | `d28iw-results.json` | `d28iwfit.py` |
| [Separating sampling corrections](../hypotheses/traced-sampling-deep-practice.md#the-conditional-update-accounts-for-most-of-the-divergence) | `d28ix-results.json` | `d28ixfit.py` |
| [Choosing deeper searches](../hypotheses/traced-sampling-deep-practice.md#selecting-for-the-whole-set-passes-an-approximate-comparison) | `d28iy-results.json` | `d28iyfit.py` |
| [Deeper practice and new solves](../hypotheses/traced-sampling-deep-practice.md#the-policy-improves-slightly-and-longer-solves-slip) | `d28iz-results.json` | `d28izgrid.py`, `d28izscore.py` |
| [Predicting which student wins](../hypotheses/traced-predicting-search-changes.md#the-price-and-the-competition-predict-who-finishes-sooner) | `d28ja-results.json` | `d28jagrab.py`, `d28jascore.py` |
| [Forecasting changes in effort](../hypotheses/traced-predicting-search-changes.md#half-the-predicted-change-in-log-volume-works-better) | `d28jb-results.json` | `d28jbgrid.py` |
| [Forecasting the effect of learning](../hypotheses/traced-predicting-search-changes.md#reprice-the-computation-when-the-language-changes) | `d28jc-results.json` | `d28jcgrid.py`, `d28jcreplay.py` |
| [Cost of forecasting](../hypotheses/traced-predicting-search-changes.md#forecasting-costs-less-than-7-of-rerunning-search) | `d28jd-results.json` | `d28jdgrid.py`, `d28jdrepeat.py`, `d28jdreplay.py` |
| [Predicting recovery from a mistake](../hypotheses/traced-predicting-search-changes.md#delaying-a-known-mistake-helps-when-it-would-recur) | `d28je-results.json` | `d28jedata.py`, `d28jegrid.py` |
| [Choosing between revisions](../hypotheses/traced-predicting-search-changes.md#large-revisions-transfer-and-small-ones-are-hard-to-rank) | `d28jf-results.json` | `d28jfdata.py`, `d28jfgrid.py` |
| [Protecting past uses](../hypotheses/traced-learning-action-conditions.md#a-perfect-record-on-past-uses-is-weak-evidence) | `d28jg-results.json` | `d28jgfit.py` |
| [Averaging possible conditions](../hypotheses/traced-learning-action-conditions.md#averaging-the-rules-recovers-a-small-improvement) | `d28jh-split.json` | `d28jhfit.py`, `d28jhscore.py`, `d28jhproof.py` |
| [Learning successive conditions](../hypotheses/traced-learning-action-conditions.md#four-steps-help-a-little-and-too-many-hurt) | `d28ji-results.json` | `d28jifit.py` |
| [Testing with arbitrary names](../hypotheses/traced-learning-when-values-are-names.md#renaming-elements-helps-on-a-narrow-set-of-mistakes) | `d28jj-results.json` | `d28jjexpanded.py`, `d28jjreference.py`, `d28jjpaired.py` |
| [Searching on named elements](../hypotheses/traced-learning-when-values-are-names.md#changing-the-examples-costs-more-answers-than-it-adds) | `d28jk-results.json` | `d28jkentry.py`, `d28jkgrid.py`, `d28jkscore.py` |
| [Translate an answer from a representative input](../hypotheses/traced-reusing-answers-under-symmetry.md#translation-saves-calls-but-misses-exceptions) | `d28jl-frozen.json`, `d28jl-results.json` | `d28jlorbit.py`, `d28jlgrid.py` |
| [Test simpler copying rules on perturbed inputs](../hypotheses/traced-reusing-answers-under-symmetry.md#changing-the-palette-exposes-other-exceptions) | `d28jm-frozen.json`, `d28jm-results.json` | `d28jmgrid.py` |
| [Choose challenge inputs from other programs](../hypotheses/traced-reusing-answers-under-symmetry.md#earlier-programs-anticipate-numeric-exceptions-and-miss-spaces) | `d28jn-prior.json`, `d28jn-results.json` | `d28jnprior.py`, `d28jngrid.py` |
| [Charge discovery and decoding for repeated calls](../hypotheses/traced-reusing-answers-under-symmetry.md#learning-eats-most-of-the-saving) | `d28jo-results.json` | `d28jocache.py`, `d28jocell.py`, `d28jogrid.py` |
| [Identify operations from unordered call counts](../hypotheses/traced-learning-from-call-counts.md#shared-counts-recover-the-meanings-of-most-calls) | `d28jp-results.json` | `d28jpbag.cpp`, `d28jpengine.py`, `d28jplearn.py`, `d28jpscore.py` |
| [Train primitive prices from unordered calls](../hypotheses/traced-learning-from-call-counts.md#ambiguous-calls-teach-useful-search-prices) | `d28jq-bills.json`, `d28jq-results.json` | `d28jqteach.py`, `d28jqlearn.py`, `d28jqgrid.py`, `d28jqscore.py` |
| [Compare call profiles with longer fixed search](../hypotheses/traced-learning-from-call-counts.md#longer-fixed-search-nearly-closes-the-gap) | `d28jr-bills.json`, `d28jr-results.json` | `d28jrrepeat.py`, `d28jrteach.py`, `d28jrscore.py` |
| [Recover a library from unordered profiles](../hypotheses/traced-learning-from-call-counts.md#reconnecting-calls-recovers-an-executable-library) | `d28js-results.json` | `d28jsconnect.py`, `d28jsgrid.py`, `d28jsscore.py` |
| [Teach search with the reconstructed library](../hypotheses/traced-learning-from-call-counts.md#the-inferred-library-recovers-most-of-the-library-gain) | `d28jt-results.json`, `d28jt-bills.json` | `d28jtlearn.py`, `d28jtgrid.py`, `d28jtscore.py` |
| [Charge the full cost of recovering the library](../hypotheses/traced-learning-from-call-counts.md#learning-from-profiles-beats-longer-search-at-covered-cost) | `d28ju-bills.json`, `d28ju-results.json` | `d28julearn.py`, `d28jugrid.py`, `d28juscore.py` |
| [Hide every call signature](../hypotheses/traced-learning-from-call-counts.md#an-expensive-lesson-can-lower-total-work) | `d28jv-results.json` | `d28jvbag.cpp`, `d28jvengine.py`, `d28jvtoy.py`, `d28jvteach.py`, `d28jvlearn.py`, `d28jvscore.py` |
| [Teach a solver with anonymous counts and answers](../hypotheses/traced-learning-from-call-counts.md#counts-and-answers-can-teach-a-solver) | `d28jw-bills.json`, `d28jw-results.json` | `d28jwteach.py`, `d28jwconnect.py`, `d28jwlearn.py`, `d28jwgrid.py`, `d28jwscore.py` |
| [Pay for expensive discoveries early](../hypotheses/traced-where-to-spend-the-first-compute.md#early-evidence-helps-by-changing-later-search) | `d28jx-results.json` | `d28jxlearn.py`, `d28jxscore.py` |
| [Vary the uncertainty passed to later searches](../hypotheses/traced-where-to-spend-the-first-compute.md#uncertain-answers-carry-much-of-the-benefit) | `d28jy-results.json` | `d28jylearn.py`, `d28jyscore.py` |
| [Transfer to unary Python functions](../hypotheses/traced-where-to-spend-the-first-compute.md#early-spending-transfers-to-python-with-a-smaller-role-for-ambiguity) | `d28jz-results.json` | `d28jzteach.py`, `d28jzlearn.py`, `d28jzscore.py` |
| [Choose lessons by remaining combinations](../hypotheses/traced-where-to-spend-the-first-compute.md#the-fewest-remaining-combinations-first) | `d28ka-results.json` | `d28kacurriculum.py`, `d28kalearn.py`, `d28kascore.py` |
| [Use a partial dictionary to teach synthesis](../hypotheses/traced-where-to-spend-the-first-compute.md#choosing-lessons-improves-synthesis-under-a-discovery-limit) | `d28kb-bills.json`, `d28kb-results.json` | `d28kbteach.py`, `d28kbmatched.py`, `d28kblearn.py`, `d28kbgrid.py`, `d28kbscore.py` |
| [Pay for choosing the next lesson](../hypotheses/traced-where-to-spend-the-first-compute.md#the-recovery-transfers-but-the-full-cost-advantage-is-uncertain) | `d28kc-bills.json`, `d28kc-results.json` | `d28kcteach.py`, `d28kclearn.py`, `d28kcgrid.py`, `d28kcscore.py` |
| [When to repeat a lesson](../hypotheses/traced-where-to-spend-the-first-compute.md#follow-up-while-the-connections-are-still-available) | `d28kd-results.json` | `d28kdbag.cpp`, `d28kdengine.py`, `d28kdtoy.py`, `d28kdlearn.py`, `d28kdscore.py` |
| [Choose narrower lessons first](../hypotheses/traced-where-to-spend-the-first-compute.md#fewer-possible-inputs-make-better-early-lessons) | `d28ke-results.json` | `d28kelearn.py`, `d28kescore.py` |
| [Teach synthesis from narrow lessons](../hypotheses/traced-where-to-spend-the-first-compute.md#starting-with-narrow-inputs-improves-synthesis) | `d28kf-bills.json`, `d28kf-results.json`, `d28kf-public.json` | `d28kflearn.py`, `d28kfgrid.py`, `d28kfscore.py`, `d28kfpublic.py` |
| [Discover contents of invented functions](../hypotheses/traced-learning-inside-new-functions.md#totals-can-identify-the-ingredients-of-an-invention) | `d28kg-results.json` | `d28kgteach.py`, `d28kgfit.py`, `d28kglearn.py`, `d28kgscore.py` |
| [Link per-function and batch counts](../hypotheses/traced-learning-inside-new-functions.md#reasoning-across-batches-adds-little) | `d28kh-results.json` | `d28khfit.py`, `d28khlearn.py`, `d28khscore.py` |
| [Build the missing functions](../hypotheses/traced-learning-inside-new-functions.md#whole-answers-identify-the-code-inside-a-new-function) | `d28ki-results.json` | `d28kiteach.py`, `d28kibodies.py`, `d28kiengine.py`, `d28kilearn.py`, `d28kiaudit.py`, `d28kiscore.py` |
| [Recognize repeated arguments](../hypotheses/traced-learning-inside-new-functions.md#identifying-two-arguments-can-recover-a-missing-function) | `d28kj-results.json` | `d28kjdecision.py`, `d28kjlearn.py`, `d28kjscore.py` |
| [Use inferred functions to solve new tasks](../hypotheses/traced-learning-inside-new-functions.md#much-of-the-solve-gain-is-still-missing) | `d28kkb-results.json`, `d28kkb-bills.json`, `d28kkb-public.json` | `d28kkteach.py`, `d28kklearn2.py`, `d28kkgrid2.py`, `d28kkscore2.py`, `d28kkpubcheck.py` |
| [Check why the inferred library trails](../hypotheses/traced-learning-inside-new-functions.md#many-losses-involve-a-function-with-just-two-possible-meanings) | `d28kl-results.json` | `d28klscore.py` |
| [Use definitions that remain uncertain](../hypotheses/traced-learning-inside-new-functions.md#keeping-uncertain-functions-recovers-most-of-the-gap) | `d28km-results.json`, `d28km-bills.json` | `d28kmrecover.py`, `d28kmlearn.py`, `d28kmgrid.py`, `d28kmscore.py` |
| [Check apparent aliases on new and actual arguments](../hypotheses/traced-learning-inside-new-functions.md#different-code-often-agrees-where-it-is-used) | `d28ko-results.json`, `d28koextra-cases.json` | `d28koscore.py`, `d28kocases.py` |
| [Compare reconstructed functions to longer search](../hypotheses/traced-learning-inside-new-functions.md#even-the-function-definitions-can-be-learned-at-covered-cost) | `d28kn-results.json`, `d28kn-bills.json` | `d28knteach.py`, `d28knlearn.py`, `d28kngrid.py`, `d28knscore2.py` |
| [Generalize an argument](../hypotheses/traced-generalizing-arguments.md#a-literal-can-become-a-useful-second-argument) | `d28kqb-results.json`, `d28kqc-checks.json` | `d28kqbuild2.py`, `d28kqscore2.py`, `d28kqconfirm.py` |
| [Test extra arguments in new searches](../hypotheses/traced-generalizing-arguments.md#the-generalizations-find-wins-and-disturb-other-answers) | `d28kr-fit.json`, `d28kr-runs.json`, `d28kr-results.json` | `d28krfit.py`, `d28krgrid.py`, `d28krscore.py` |
| [Track the work of indistinguishable arguments](../hypotheses/traced-preserving-distinctions.md#a-conflict-delays-many-attempts-and-few-executions) | `d28kp-results.json` | `d28kpgrid.py`, `d28kpcreate.py`, `d28kpsurvey.hpp`, `d28kpprime.py`, `d28kpentry.py`, `d28kpcell.sh` |
| [Probing before practice](../hypotheses/traced-delaying-families-of-calls.md#probing-before-practice-makes-the-first-search-cheaper) | `d28ks-panel.json`, `d28ks-checks.json`, `d28ks-results.json` | `d28ksprobe.py`, `d28ksgrid.py`, `d28ksentry.py`, `d28kscell.sh` |
| [Spending the probe savings](../hypotheses/traced-delaying-families-of-calls.md#extra-search-gains-less-than-a-quarter-point) | `d28kt-bills.json`, `d28kt-results.json` | `d28ktgrid.py`, `d28ksgrid.py` |
| [Passing predictions to new functions](../hypotheses/traced-delaying-families-of-calls.md#inheritance-saves-calls-and-misses-the-larger-budget) | `d28kv-bills.json`, `d28kv-results.json` | `d28kvgrid.py`, `d28kventry.py`, `d28kvcell.sh` |
| [Learning a calling convention](../hypotheses/traced-discovering-signatures.md#varying-each-argument-exposes-accidental-success) | `d28kw-frozen.json`, `d28kw-results.json` | `d28kwgrid.py`, `d28ksprobe.py` |
| [Searching with inferred signatures](../hypotheses/traced-discovering-signatures.md#one-guess-per-operation-keeps-every-program) | `d28kx-results.json` | `d28kxentry.py`, `d28kxcell.sh`, `d28kxgrid.py` |
| [A short test for input signatures](../hypotheses/traced-discovering-signatures.md#old-operations-teach-a-short-test-for-new-ones) | `d28ky-calls.json`, `d28ky-results.json` | `d28kyplan.py`, `d28kygrid.py` |
| [Python transfer of input tests](../hypotheses/traced-discovering-signatures.md#python-exposes-more-working-inputs-than-declarations) | `d28kz-frozen.json`, `d28kz-results.json` | `d28kzgrid.py`, `d28kyplan.py` |
| [Old code on new types](../hypotheses/traced-discovering-signatures.md#old-code-on-new-types-shortens-verified-programs) | `d28la-results.json`, `d28la1-paths.json`, `d28la2-paths.json` | `d28lafix.py`, `d28kzgrid.py` |
| [Live search with new uses](../hypotheses/traced-discovering-signatures.md#shorter-demonstrations-did-not-improve-search) | `d28lb-results.json` | `d28lbgrid.py`, `d28lbcell.py` |
| [Delays with verification](../hypotheses/traced-delaying-families-of-calls.md#early-verification-and-delayed-execution-save-different-work) | `d28lc-bills.json`, `d28lc-results.json` | `d28lcgrid.py`, `d28lcpractice.py`, `d28lccreate.py`, `d28lcdefer.hpp`, `d28lcentry.py` |
| [Learning initial prices from probes](../hypotheses/traced-learning-prices-without-requests.md#operation-cost-predicts-time-better-than-usefulness) | `d28ld-panel.json`, `d28ld-results.json` | `d28ldgrid.py`, `d28ldprior.py`, `d28ldmake.py`, `d28ldentry.py` |
| [Learning when to stop](../hypotheses/traced-pricing-answers.md#a-learned-early-exit-fits-twice-the-limit-and-gains-three-quarters-of-a-point) | `d28le-bills.json`, `d28le-results.json`, `d28le-replay.json` | `d28legrid.py`, `d28lelearn.py`, `d28lefit.py`, `d28lever.py`, `d28lepair.py` |
| [Predicting early exits on dev](../hypotheses/traced-pricing-answers.md#prediction-saves-time-at-200k-on-dev-and-misses-the-smaller-budget) | `d28lf-frozen.json`, `d28lf-results.json` | `d28lfcost.py`, `d28lfchecked.py`, `d28abentry.py` |
| [Learning from easy answers](../hypotheses/traced-shallow-to-deep.md#easy-answers-help-set-the-next-prices-but-leave-a-gap) | `d28lg-results.json`, `d28lg-first.rows.jsonl` | `d28lggrid.py`, `d28lgentry.py`, `d28lgcell.sh` |
| [Discovering an unfamiliar menu](../hypotheses/traced-using-an-unfamiliar-computer.md#the-solver-recovered-the-interface-but-still-needed-search-advice) | `d28lh-discovery.json`, `d28lh-results.json` | `d28lhdiscover.py`, `d28lhentry.py`, `d28lhgrid.py` |
| [Making harder exercises](../hypotheses/traced-composing-practice-questions.md#making-harder-questions-did-not-improve-the-price-model) | `d28li-results.json`, `d28li-chain.exercises.json` | `d28lifit.py`, `d28ligrid.py` |
| [Rewriting after a change of machine](../hypotheses/traced-recovering-operations.md#rewriting-old-answers-recovered-most-of-a-selected-loss) | `d28lj-removed.json`, `d28lj-results.json` | `d28ljmentor.py`, `d28ljentry.py`, `d28ljgrid.py` |
| [Less confidence in easy lessons](../hypotheses/traced-composing-practice-questions.md#less-confident-advice-matched-the-shuffled-lessons-on-tune) | `d28lk-results.json` | `d28lkfit.py`, `d28lkgrid.py` |
| [Cost of running an answer](../hypotheses/traced-composing-practice-questions.md#a-correct-but-expensive-answer-explains-most-of-the-extra-cpu) | `d28lkclock-results.json` | `d28lkclock.py` |
| [Random changes of machine](../hypotheses/traced-recovering-operations.md#migration-after-random-changes-comes-close-to-starting-over) | `d28ll-results.json` | `d28llgrid.py`, `d28llentry.py`, `d28llmentor.py` |
| [Weaker advice from easy answers](../hypotheses/traced-composing-practice-questions.md#a-smaller-conditional-effect-after-short-practice) | `d28lm-results.json` | `d28lmgrid.py`, `d28lmfit.py` |
| [Missing calls that block transfer](../hypotheses/traced-recovering-operations.md#recovering-more-names-can-restore-fewer-solutions) | `d28llfreq-results.json` | `d28llfreq.py` |
| [Learning from final answers alone](../hypotheses/traced-recovering-operations.md#final-answers-taught-substitutions-useful-inside-other-programs) | `d28ln-frozen.json`, `d28ln-results.json` | `d28lnsnapshot.py`, `d28lnentry.py`, `d28lngrid.py`, `d28lnverify.py` |
| [Teaching a counterexample](../hypotheses/traced-recovering-operations.md#teaching-a-counterexample-helped-more-than-prioritizing-repairs) | `d28lo-frozen.json`, `d28lo-results.json` | `d28lofit.py`, `d28locost.py`, `d28loreplay.py` |
| [Public stopping rule](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-answers-and-most-of-the-savings) | `d28lp-results.json` | `d28lpgrid.py`, `d28lpfit.py` |
| [New solves after repair](../hypotheses/traced-recovering-operations.md#the-most-useful-repairs-remain-callable) | `d28lq-check.json`, `d28lq-results.json` | `d28lqcheck.py`, `d28lqfit.py`, `d28lqgrid.py` |
| [Group call totals by similarity](../hypotheses/traced-learning-from-pooled-calls.md#grouping-similar-requests-preserves-most-of-the-predictive-gain) | `d28ls-results.json` | `d28lsteach.py`, `d28lspool.py`, `d28lsgrid.py` |
| [Rebuilding calls with the repository code](../hypotheses/traced-recovering-operations.md#rebuilding-calls-with-the-repository-code) | `d28lu-final-results.json` | `d28luconfirm.py` |
| [Practicing again after repair](../hypotheses/traced-recovering-operations.md#fresh-practice-with-rebuilt-operations-solves-the-most) | `d28lr-bills.json`, `d28lr-caps.json`, `d28lr-results.json`, `d28ly-results.json` | `d28lrgrid.py`, `d28lrcaps.py`, `d28lygrid.py` |
| [Only counting unfamiliar wins](../hypotheses/traced-recovering-operations.md#new-combinations-after-rebuilding-and-practicing-again) | `d28ma-results.json`, `d28lr-results.json`, `d28ly-results.json` | `d28magrid.py` |
| [Solving with grouped counts](../hypotheses/traced-learning-from-pooled-calls.md#even-division-preserved-most-of-the-solve-gain) | `d28lt-bills.json`, `d28lt-results.json` | `d28ltgrid.py`, `d28lspool.py`, `d28lsteach.py` |
| [Changing one argument](../hypotheses/traced-learning-domains.md#additional-probes-catch-fewer-valid-inputs-but-still-flag-answers) | `d28lv-results.json`, `d28lv-practice-panel.json`, `d28lv-deploy-panel.json` | `d28lvprobe.py`, `d28lvcreate.py`, `d28lvgrid.py` |
| [Early practice](../hypotheses/traced-learning-domains.md#practice-refutes-mistakes-but-leaves-little-work-to-avoid) | `d28mc-results.json`, `d28mc-observe-panel.json`, `d28mc-test-panel.json` | `d28mcgrid.py`, `d28mccreate.py`, `d28mcentry.py` |
| [Keeping a policy and synthetic tests](../hypotheses/traced-recovering-operations.md#the-policy-and-tests-work-without-the-practice-archive) | `d28lw-frozen.json`, `d28lw-results.json` | `d28lwpack.py`, `d28lwport.py`, `d28lwgrid.py`, `d28lwchecked.py` |
| [Asking extra questions with the predictor](../hypotheses/traced-pricing-answers.md#more-solves-from-the-extra-questions-alone) | `d28lx-cells.json`, `d28lx-results.json` | `d28lxentry.py`, `d28lxgrid.py` |
| [Updating prices with early exits](../hypotheses/traced-learning-while-practising.md#cheaper-practice-lost-too-much-at-the-shorter-limit) | `d28md-bills.json`, `d28md-results.json` | `d28mdgrid.py`, `d28mdentry.py`, `d28iqteach.py` |
| [Choosing examples by rehearsal](../hypotheses/traced-recovering-operations.md#rehearsing-a-loss-teaches-which-examples-to-keep) | `d28lz-frozen.json`, `d28lz-results.json` | `d28lzgrid.py`, `d28lzmem.py`, `d28lzsolve.py` |
| [Reproduce a portable policy](../hypotheses/traced-recovering-operations.md#the-public-transfer-procedure-reproduces-the-saved-policy) | `d28me-results.json`, `d28lw-frozen.json` | `d28megrid.py`, `d28lwport.py` |
| [Extra questions at a measured limit](../hypotheses/traced-pricing-answers.md#more-questions-fit-the-same-budget-and-improve-solves) | `d28mf-frozen.json`, `d28mf-results.json` | `d28mfgrid.py`, `d28mfentry.py`, `d28mfcheck.py` |
| [Combined solver on traced dev](../hypotheses/traced-pricing-answers.md#the-short-job-improves-from-6583-to-6783-on-reused-dev) | `d28mg-training.json`, `d28mg-frozen.json`, `d28mg-results.json` | `d28mggrid.py`, `d28mgcheck.py`, `d28mfentry.py` |
| [Paying once for unfamiliar calls](../hypotheses/traced-nested-languages.md#a-shared-charge-rarely-gets-shared) | `d28mh-cells.json`, `d28mh-results.json` | `d28mhgrid.py`, `d28mhentry.py`, `d28mhcreate.py` |
| [Identifying calls without names](../hypotheses/traced-identifying-a-changed-machine.md#a-few-adaptive-tests-recognize-familiar-behavior) | `d28mi-results.json` | `d28miidentify.py`, `d28migrid.py` |
| [Reproducing the short job](../hypotheses/traced-pricing-answers.md#public-commands-reproduce-the-combined-solver) | `d28mj-cells.json`, `d28mj-results.json` | `d28mjgrid.py`, `d28lpgrid.py`, `d28mfcheck.py` |
| [Near matches and mistakes](../hypotheses/traced-agreement-across-searches.md#near-matches-predict-mistakes-on-new-problems) | `d28ml-cells.json`, `d28ml-results.json` | `d28mlcreate.py`, `d28mlentry.py`, `d28mlgrid.py`, `d28mlscore.py` |
| [Reviewing the riskiest answers](../hypotheses/traced-agreement-across-searches.md#selecting-likely-errors-buys-expensive-reviews) | `d28mm-results.json` | `d28mmchecked.py`, `d28mlscore.py`, `d28ffgrid.py` |
| [Discarding doubtful practice answers](../hypotheses/traced-agreement-across-searches.md#cleaner-practice-lessons-lose-useful-experience) | `d28mn-ungraded.json`, `d28mn-results.json` | `d28mnteach.py`, `d28mngrid.py`, `d28mncell.sh`, `d28mlcreate.py`, `d28mlentry.py` |
| [Challenging the identification](../hypotheses/traced-identifying-a-changed-machine.md#learned-challenges-expose-unfamiliar-operations-on-this-panel) | `d28mo-results.json` | `d28mogrid.py`, `d28mochoose.py`, `d28miidentify.py` |
| [Verifying those lessons](../hypotheses/traced-agreement-across-searches.md#checking-just-the-doubtful-lessons-fails-to-improve-learning) | `d28mn-ungraded.json`, `d28mp-results.json` | `d28mpgrid.py`, `d28mncell.sh` |
| [Composing saved responses](../hypotheses/traced-identifying-a-changed-machine.md#old-response-tables-teach-challenges-on-a-different-machine) | `d28mq-results.json`, `d28mr-results.json` | `d28mqchoose.py`, `d28mqgrid.py`, `d28mrgrid.py`, `d28mogrid.py` |
| [The shared planner](../hypotheses/traced-identifying-a-changed-machine.md#the-shared-planner-reproduces-both-machines) | `d28ms-results.json`, `d28ms-alternate.json` | `d28msmatch.py`, `d28msorder.py`, [public example](#recognize-a-call-without-its-name) |
| [Choosing groups from earlier feedback](../hypotheses/traced-learning-from-pooled-calls.md#a-pilot-loses-valuable-neighbors) | `d28mt-results.json` | `d28mtplan.py`, `d28mtgrid.py`, `d28lspool.py` |
| [Crossing batch totals](../hypotheses/traced-learning-from-pooled-calls.md#overlap-improves-prediction-with-few-exact-assignments) | `d28mu-results.json` | `d28mugrid.py`, `d28muplan.py` |
| [Choosing totals to match the model](../hypotheses/traced-learning-from-pooled-calls.md#choose-groups-for-the-features-the-learner-uses) | `d28mw-results.json` | `d28mwgrid.py`, `d28mwplan.py` |
| [Choosing a compact practice exam](../hypotheses/traced-teaching-with-fewer-examples.md#unusual-pairs-miss-many-errors-as-a-first-test) | `d28my-results.json` | `d28myselect.py`, `d28mygrid.py` |
| [Solving with overlapping totals](../hypotheses/traced-learning-from-pooled-calls.md#overlap-keeps-most-of-the-gain-and-misses-longer-programs) | `d28mv-results.json` | `d28mvgrid.py`, `d28ltgrid.py` |
| [Starting with a typical pair](../hypotheses/traced-teaching-with-fewer-examples.md#a-typical-first-example-helps-once) | `d28mz-results.json` | `d28mzcheck.py`, `d28myselect.py` |
| [Solving from feature totals](../hypotheses/traced-learning-from-pooled-calls.md#better-action-predictions-did-not-mean-better-solutions) | `d28mx-results.json`, `d28mw-results.json` | `d28mxgrid.py`, `d28mvgrid.py`, `d28mwplan.py` |
| [Predicting output ranges](../hypotheses/traced-delaying-families-of-calls.md#output-ranges-exclude-valid-answers-and-leave-little-work-to-avoid) | `d28nb-results.json`, `d28nb-practice-panel.json` | `d28nbgrid.py`, `d28nbprobe.py`, `d28nbwatch.hpp`, `d28nbcreate.py` |
| [Changing the practice exam](../hypotheses/traced-teaching-with-fewer-examples.md#diversity-gives-more-correct-lessons-with-no-clear-benefit-on-new-requests) | `d28na-cells.json`, `d28na-results.json` | `d28navgrid.py`, `d28naventry.py`, `d28naread.py`, `d28myselect.py` |
| [Teaching before any tasks](../hypotheses/traced-recovering-operations.md#a-teacher-without-task-history-improves-the-whole-job) | `d28mb-frozen.json`, `d28mb-results.json` | `d28mbpaired.py`, `d28mbteach.py`, `d28mbentry.py` |
| [Separating what the teacher changes](../hypotheses/traced-teaching-with-fewer-examples.md#a-different-exam-helps-prices-but-hurts-function-selection-on-tune) | `d28nc-results.json` | `d28nccross.py`, `d28naread.py` |
| [Correcting only price lessons](../hypotheses/traced-teaching-with-fewer-examples.md#correcting-failed-answers-for-prices-alone-misses-the-target) | `d28ne-results.json`, `d28na-cells.json` | `d28negrid.py`, `d28nccross.py`, `d28naread.py` |
| [Moving a solver without operation names](../hypotheses/traced-identifying-a-changed-machine.md#a-learned-policy-survives-the-loss-of-operation-names) | `d28mk-views.json`, `d28mk-results.json` | `d28mkbind.py`, `d28mkrestore.py`, `d28mkgrid.py` |
| [Adding deep price lessons](../hypotheses/traced-teaching-with-fewer-examples.md#the-price-gain-comes-from-adding-lessons-and-changing-paths) | `d28nf-results.json` | `d28nfgrid.py`, `d28negrid.py`, `d28nccross.py` |
| [Short retries inside practice](../hypotheses/traced-teaching-with-fewer-examples.md#a-short-retry-adds-useful-lessons-inside-the-original-attempt-limit) | `d28ng-results.json`, `d28ng-retry.jsonl.gz` | `d28nggrid.py`, `d28ngentry.py`, `d28ngcell.sh` |
| [Binding the calls with the public code](../hypotheses/traced-identifying-a-changed-machine.md#the-public-adapter-reproduces-the-transferred-policies) | `d28nh-results.json` | `d28nhgrid.py`, `d28mkgrid.py` |
| [Keeping shortcuts after practice](../hypotheses/traced-recovering-operations.md#the-pupil-relies-on-the-shortcuts-it-practised-with) | `d28nd-results.json` | `d28ndgrid.py`, `d28ndcell.sh`, `d28mbpaired.py` |
| [New views of the same verified solution](../hypotheses/traced-consistent-views.md#a-new-view-of-a-verified-solution-misses-the-solve-threshold) | `d28nj-results.json` | `d28njgrid.py`, `d28navgrid.py`, `d28naread.py` |
| [Pricing the inline retry](../hypotheses/traced-teaching-with-fewer-examples.md#a-retry-pays-for-more-lessons-but-misses-on-long-programs) | `d28ni-results.json`, `d28ni-frozen.json` | `d28nigrid.py`, `d28nientry.py`, `d28nifit.py`, `d28nicheck.py` |
| [Predicting where corrections help](../hypotheses/traced-selecting-a-policy.md#correction-likelihood-predicts-a-lesson-better-than-its-use) | `d28nl-results.json` | `d28nlgrid.py`, `d28nicheck.py` |
| [Skipping answers in a stream](../hypotheses/traced-learning-changes-of-state.md#skipping-answers-changes-when-learning-pays) | `d28nk-results.json` | `d28nkgrid.py`, `d28nkcell.py`, `d28hmcell.py` |
| [The old policy can price new calls](../hypotheses/traced-first-prices.md#the-old-policy-predicts-how-to-use-an-unfamiliar-function) | `d28nn-results.json`, `d28nn-0-fit.npz` | `d28nncore.py`, `d28nngrid.py` |
| [Checking a new operation](../hypotheses/traced-identifying-a-changed-machine.md#two-checks-recover-the-lost-solves) | `d28nm-views.json`, `d28nm-results.json` | `d28nmbind.py`, `d28nmpaired.py` |
| [Live use of unfamiliar functions](../hypotheses/traced-first-prices.md#useful-functions-but-little-benefit-from-the-predicted-prices) | `d28no-results.json` | `d28nogrid.py`, `d28noentry.py`, `d28nocell.sh` |
| [Switching between workloads](../hypotheses/traced-learning-changes-of-state.md#the-changing-workload-needs-closer-timing-pairs) | `d28np-results.json` | `d28npcell.py`, `d28npgrid.py` |
| [Learning when to use a new function](../hypotheses/traced-first-prices.md#call-contexts-account-for-most-of-the-gain) | `d28nq-results.json` | `d28nqgrid.py` |
| [Independent learners recognizing calls](../hypotheses/traced-first-prices.md#recognizing-a-function-in-an-independent-search-history) | `d28nr-results.json` | `d28nrcore.py`, `d28nrgrid.py` |
| [Asking about earlier inputs](../hypotheses/traced-first-prices.md#random-old-inputs-beat-the-diversity-rule) | `d28nt-results.json` | `d28ntpast.py`, `d28ntpastgrid.py` |
| [Checking proposed uses](../hypotheses/traced-first-prices.md#test-the-proposed-use-before-trusting-a-match) | `d28nu-results.json` | `d28nugrid.py`, `d28nuexamine.py` |
| [Learning on changing workloads](../hypotheses/traced-learning-changes-of-state.md#learning-pays-on-top-of-a-selective-cache) | `d28ns-results.json` | `d28nsgrid.py`, `d28nscell.py` |
| [Learning from requested answers](../hypotheses/traced-learning-changes-of-state.md#requested-answers-teach-the-rules-but-miss-rare-failures) | `d28nw-results.json` | `d28nwgrid.py`, `d28nwcore.py` |
| [Learning on a stranger’s library](../hypotheses/traced-first-prices.md#learning-from-unfamiliar-functions-reaches-the-exact-match-baseline) | `d28nv-results.json` | `d28nvgrid.py` |
| [Checking every symbol](../hypotheses/traced-learning-changes-of-state.md#covering-every-position-can-miss-a-rare-interaction) | `d28nx-results.json`, `d28nx-stress.json` | `d28nxgrid.py`, `d28nxcore.py`, `d28nxstress.py` |
| [Preferring even use across searches](../hypotheses/traced-first-prices.md#favoring-even-demand-across-searches-did-not-help) | `d28ny-results.json` | `d28nycheck.py` |
| [Changing the alphabet](../hypotheses/traced-learning-changes-of-state.md#all-pairs-pass-on-a-range-where-longer-requests-fail) | `d28nz-results.json` | `d28nzgrid.py`, `d28nzcore.py` |
| [Mixing short and long checks](../hypotheses/traced-learning-changes-of-state.md#a-short-test-and-a-long-reversal-caught-the-false-updates) | `d28ob-results.json` | `d28obgrid.py`, `d28obcore.py` |
| [Fresh splits](../hypotheses/traced-first-prices.md#the-split-bonus-behaves-like-independent-noise) | `d28oa-results.json` | `d28oagrid.py` |
| [Following the same argument across examples](../hypotheses/traced-roles-across-examples.md#preserving-roles-changes-the-single-input-solves) | `d28oc-results.json` | `d28ocgrid.py`, `d28ocentry.py`, `d28occell.sh` |
| [Timing the new learner](../hypotheses/traced-learning-changes-of-state.md#the-first-direct-answers-pay-for-learning-at-different-rates) | `d28od-results.json` | `d28odgrid.py`, `d28odcell.py` |
| [Hiding single-demonstration functions](../hypotheses/traced-retrieving-rare-functions.md#executing-the-rare-functions-made-little-difference) | `d28oe-results.json` | `d28oegrid.py` |
| [Public prefix updates](../hypotheses/traced-learning-changes-of-state.md#replaying-the-reusable-prefix-learner) | `d28oh-results.json` | `d28ohgrid.py` |
| [Switching fits for selected calls](../hypotheses/traced-roles-across-examples.md#changing-shared-training-explains-the-single-input-loss) | `d28of-results.json` | `d28ofgrid.py`, `d28ofentry.py`, `d28ofcell.sh` |
| [Balancing each timing position](../hypotheses/traced-learning-changes-of-state.md#learning-on-requests-paid-by-375-of-demand) | `d28og-results.json` | `d28oggrid.py`, `d28odcell.py` |
| [Computing only requested values](../hypotheses/traced-learning-changes-of-state.md#the-caller-and-the-learner-need-different-answers) | `d28ok-results.json` | `d28okgrid.py`, `d28okcore.py` |
| [Pricing each possible next action](../hypotheses/traced-learning-from-possible-answers.md#targeting-exploration-by-the-hypothetical-update-did-not-help) | `d28oj-results.json` | `d28ojfix.py`, `d28ojcore.py`, `d28ojentry.py`, `d28ojcell.sh` |
| [Timing the original public learner](../hypotheses/traced-learning-changes-of-state.md#the-original-public-learner-saved-time-on-both-machines) | `d28oi-results.json` | `d28oigrid.py`, `d28oicell.py`, `d28odcell.py` |
| [Batch prefix evaluation](../hypotheses/traced-learning-changes-of-state.md#batch-serving-preserved-the-decisions-and-the-refusals) | `d28ol-results.json` | `d28olgrid.py` |
| [Adding or changing a call](../hypotheses/traced-alternative-fragments.md#adding-a-missing-operation-exposes-more-possible-repairs) | `d28on-frozen.json`, `d28on-results.json` | `d28ongrid.py`, `d28onedit.py`, `d28onscore.py` |
| [Learning to select a repair](../hypotheses/traced-alternative-fragments.md#a-judge-of-single-edits-barely-changes-the-solve-rate) | `d28op-lessons.json`, `d28op-decisions.json`, `d28op-results.json` | `d28oppractice.py`, `d28opmodel.py`, `d28opfit.py`, `d28opscore.py` |
| [Timing the batch learner](../hypotheses/traced-learning-changes-of-state.md#learning-still-pays-after-batching-but-the-incremental-gain-varies) | `d28om-results.json` | `d28omgrid.py`, `d28omprior.py`, `d28oicell.py` |
| [Ranking long checks](../hypotheses/traced-learning-changes-of-state.md#previous-failures-rank-long-checks-but-cannot-safely-remove-them) | `d28oo-frozen.json`, `d28oo-results.json` | `d28ooget.py`, `d28oofix.py`, `d28ooscore.py` |
| [Comparing behavior after an edit](../hypotheses/traced-alternative-fragments.md#seeing-a-disagreement-still-leaves-the-choice-unresolved) | `d28oq-features.json`, `d28oq-decisions.json`, `d28oq-results.json` | `d28oqgrid.py`, `d28oqfit.py`, `d28oqscore.py` |
| [Using an edit as a lesson](../hypotheses/traced-alternative-fragments.md#more-verified-repairs-improve-practice-but-not-transfer) | `d28os-results.json` | `d28osgrid.py`, `d28nigrid.py` |
| [Merging rules across input ranges](../hypotheses/traced-merging-updates.md#matching-local-operations-is-insufficient-on-mixed-inputs) | `d28ot-frozen.json`, `d28ot-results.json` | `d28otgrid.py`, `d28otscore.py` |
| [Allowing equivalent update rules](../hypotheses/traced-merging-updates.md#equivalent-local-rules-recover-every-correct-joint-rule-on-this-panel) | `d28ou-frozen.json`, `d28ou-results.json` | `d28ougrid.py`, `d28oucore.py`, `d28ouscore.py` |
| [Public checked merge](../hypotheses/traced-merging-updates.md#a-reusable-merge-reproduces-the-frozen-decisions) | `d28ov-results.json` | `d28ovgrid.py` |
| [Learning which substitutions recur](../hypotheses/traced-alternative-fragments.md#most-useful-substitutions-have-no-earlier-direct-comparison) | `d28ow-decisions.json`, `d28ow-results.json` | `d28owgrid.py`, `d28owcore.py`, `d28owscore.py` |
| [Predicting late search updates](../hypotheses/traced-sampling-deep-practice.md#the-early-learner-solves-more-unfinished-requests-but-predicts-little-of-the-update) | `d28ox-proxy.json`, `d28ox-results.json` | `d28oxgrid.py`, `d28oxstats.py`, `d28oxscore.py` |
| [Running short practice directly](../hypotheses/traced-sampling-deep-practice.md#ordinary-short-practice-reproduced-the-prefix) | `d28oz-results.json` | `d28ozgrid.py`, `d28ozcell.sh` |
| [Letting the student finish practice](../hypotheses/traced-sampling-deep-practice.md#rebuilding-after-a-short-student-search-preserves-more-of-the-solve-rate) | `d28oy-fits.json`, `d28oy-results.json` | `d28oyfix.py`, `d28oxgrid.py`, `d28nogrid.py` |
| [Paying for student practice](../hypotheses/traced-sampling-deep-practice.md#changing-teachers-saves-time-with-a-loss-on-longer-problems) | `d28pa-training.json`, `d28pa-frozen.json`, `d28pa-results.json`, `d28pafix.log` | `d28paentry.py`, `d28pagrid.py`, `d28pafix.py` |
| [Disabling the first inventions](../hypotheses/traced-inventing-small-functions.md#earlier-inventions-change-which-lessons-survive) | `d28pb-fits.json`, `d28pb-deployed.json`, `d28pb-results.json` | `d28pbgrid.py`, `d28pbcell.sh`, `d28pbscore.py` |
| [Changing teachers on typed lists](../hypotheses/search-learning-across-machines.md#a-short-student-restart-loses-on-typed-lists) | `d28pc-results.json`, `d28pc.log` | `d28pcgrid.py` |
| [Deferring invention](../hypotheses/traced-sampling-deep-practice.md#a-simpler-intermediate-learner-loses-useful-lessons) | `d28pd-fits.json`, `d28pd-results.json`, `d28pd.log` | `d28pdgrid.py`, `d28oyfix.py` |
| [Learning under changing demand](../hypotheses/traced-learning-changes-of-state.md#learning-still-saves-time-when-demand-changes) | `d28or-results.json`, `d28or.log`, `study-d28or.log` | `d28orgrid.py`, `d28orcell.py`, `d28odcell.py` |
| [Remembering earlier typed calls](../hypotheses/search-learning-across-machines.md#free-repeats-recover-practice-solutions-but-little-transfer) | `d28pf-results.json`, `d28pf-deep-repeats.json`, `d28pf-deep2-repeats.json` | `d28pfgrid.py`, `d28pcgrid.py` |
| [Public student practice](../hypotheses/traced-sampling-deep-practice.md#public-student-practice-reproduced-the-lessons-and-saved-time) | `d28pe-results.json`, `d28pe-parity.json`, `d28pe-frozen.json` | `d28pegrid.py`, `d28pafix.py` |
| [Which requests get solved](../hypotheses/search-learning-across-machines.md#a-bias-in-which-requests-get-solved-can-survive-retraining) | `d28ph-results.json`, `d28phs-fits.json`, `d28phs-results.json` | `d28phcore.py`, `d28phtyped.py`, `d28phstack.py` |
| [Rechecking the expression effect](../hypotheses/traced-inventing-small-functions.md#the-expression-effect-did-not-replicate-on-separate-sources) | `d28pg-fits.json`, `d28pg-original.json`, `d28pg-tune.json`, `d28pg-results.json` | `d28pggrid.py`, `d28pgscore.py` |
| [Shorter practice on reused dev](../hypotheses/traced-sampling-deep-practice.md#full-practice-still-leads-on-reused-dev) | `d28pi-training.json`, `d28pi-frozen.json`, `d28pi-results.json` | `d28pigrid.py`, `d28picheck.py` |
| [Discounting calls favored by the student](../hypotheses/search-learning-across-machines.md#the-price-change-identifies-the-solver-better-than-it-guides-learning) | `d28pj-results.json`, `d28pjs-fits.json`, `d28pjs-results.json` | `d28pjcore.py`, `d28pjtyped.py`, `d28pjstack.py` |
| [On fresh typed goals](../hypotheses/search-learning-across-machines.md#discounting-favored-calls-helps-on-fresh-goals-for-typed-lists) | `d28pk-results.json`, `d28pk-deep0.json`, `d28pk-deep20.json` | `d28pkgrid.py`, `d28pjtyped.py` |
| [Extending a single program](../hypotheses/traced-merging-updates.md#unfamiliar-symbols-can-break-a-locally-correct-update) | `d28pl-frozen.json`, `d28pl-results.json` | `d28plcore.py`, `d28plgrid.py`, `d28plscore.py` |
| [Discarding rejected behavior](../hypotheses/traced-asking-for-feedback.md#a-wrong-verdict-can-rule-out-many-programs-at-once) | `d28pm-results.json`, `d28pm-menu-0.json` | `d28pmgrid.py`, `d28pmcore.py` |
| [Teaching a corrected answer](../hypotheses/traced-asking-for-feedback.md#correcting-the-current-answer-does-not-guarantee-better-lessons) | `d28pn-fits.json`, `d28pn-results.json` | `d28pngrid.py` |
| [Checking new symbols together](../hypotheses/traced-merging-updates.md#an-update-can-preserve-an-error-no-new-pair-reveals) | `d28po-frozen.json`, `d28po-results.json` | `d28pogrid.py`, `d28poscore.py` |
| [Planning binary questions](../hypotheses/traced-asking-for-feedback.md#two-bits-leave-little-room-for-better-selection) | `d28pp-frozen.json`, `d28pp-results.json` | `d28ppfix.py`, `d28ppscore.py`, `d28pptree.py` |
| [Checking close alternatives](../hypotheses/traced-asking-for-feedback.md#the-smallest-price-gap-is-a-strong-rule-for-using-scarce-replies) | `d28ps-results.json`, `d28ps-frozen.json` | `d28psgrid.py`, `d28pspick.py`, `d28psscore.py` |
| [Planning shared answers](../hypotheses/traced-planning-shared-answers.md#a-few-simple-relationships-supply-many-of-the-python-answers) | `d28pt-results.json`, `d28pt-frozen.json`, `d28pt-links.json` | `d28ptgrid.py`, `d28ptcore.py`, `d28ptscore.py`, `d28ptlinks.py` |
| [A smaller paid job](../hypotheses/traced-fast-bootstrap.md#short-practice-leads-inside-the-budget-but-misses-the-stronger-check) | `d28pq-results.json`, `d28pq-frozen.json` | `d28pqgrid.py`, `d28pqcheck.py` |
| [Rounding the prices](../hypotheses/traced-rounding-search-prices.md#the-direction-of-the-rounding-error-matters-more-than-precision) | `d28pr-results.json`, `d28pr-frozen.json` | `d28prgrid.py`, `d28prcode.py`, `d28prscore.py` |
| [Using the first failure during search](../hypotheses/traced-asking-for-feedback.md#searching-with-the-failed-check-repairs-more-programs) | `d28pv-results.json`, `d28pv-frozen.json` | `d28pvcore.py`, `d28pvgrid.py`, `d28pvscore.py` |
| [Diagnosing a change through callers](../hypotheses/traced-learning-from-caller-tests.md#a-good-fixed-order-recovers-every-changed-binding) | `d28pz-frozen.json`, `d28pz-results.json` | `d28pzgrid.py`, `d28pzdecision.py`, `d28pzscore.py` |
| [Paying for shared answers](../hypotheses/traced-planning-shared-answers.md#buying-demonstrations-separately-erases-the-savings-on-every-machine) | `d28pw-frozen.json`, `d28pw-reference.json`, `d28pw-results.json` | `d28pwgrid.py`, `d28pwcell.py`, `d28pwserve.py`, `d28pwscore.py` |
| [Searching for disagreement](../hypotheses/traced-search-for-disagreement.md#the-next-ordinary-candidate-offers-more-room-to-improve) | `d28px-frozen.json`, `d28px-results.json` | `d28pxgrid.py`, `d28pxcore.py`, `d28pxscore.py` |
| [Learning from paid answers](../hypotheses/traced-planning-shared-answers.md#learning-on-the-first-batch-saves-cpu-on-numbers-and-fails-a-text-replay) | `d28py-frozen.json`, `d28py-reference.json`, `d28py-results.json` | `d28pygrid.py`, `d28pycell.py`, `d28pyserve.py`, `d28pyscore.py` |
| [Short challenges](../hypotheses/traced-planning-shared-answers.md#short-challenges-solve-the-known-problem-and-fail-on-other-programs) | `d28qa-frozen.json`, `d28qa-results.json` | `d28qagrid.py`, `d28qascore.py` |
| [Learning checks from old failures](../hypotheses/traced-planning-shared-answers.md#earlier-failures-teach-a-numerical-check-that-misses-text-mistakes) | `d28qb-orders.json`, `d28qb-frozen.json`, `d28qb-results.json` | `d28qbgrid.py`, `d28qbapply.py`, `d28qbscore.py` |
| [Reserving checks for new errors](../hypotheses/traced-planning-shared-answers.md#one-learned-check-and-a-reserve-for-novel-failures-work-together-on-python) | `d28qc-orders.json`, `d28qc-frozen.json`, `d28qc-results.json` | `d28qcapply.py`, `d28qcscore.py` |
| [Forecasting whether to check](../hypotheses/traced-choosing-when-to-check.md#a-useful-forecast-still-makes-search-slower) | `d28qd-frozen.json`, `d28qd-results.json` | `d28qdfix.py`, `d28qdread.py` |
| [Paying to challenge shortcuts](../hypotheses/traced-planning-shared-answers.md#systematic-checks-preserve-the-savings-on-longer-jobs) | `d28qe-frozen.json`, `d28qe-reference.json`, `d28qe-results.json` | `d28qecell.py`, `d28qegrid.py`, `d28qescore.py` |
| [The shared learner](../hypotheses/traced-planning-shared-answers.md#the-public-learner-saves-time-when-the-caller-can-see-only-answers) | `d28qf-frozen.json`, `d28qf-reference.json`, `d28qf-results.json` | `d28qfcell.py`, `d28qfgrid.py`, `d28qfscore.py` |
| [Reproducing the output distribution](../hypotheses/traced-reproducing-the-outputs.md#the-closer-output-distribution-spoiled-more-good-answers-than-it-repaired) | `d28qg-frozen.json`, `d28qg-results.json` | `d28qggrid.py`, `d28qgscore.py` |
| [Learning a coarse model of execution](../hypotheses/traced-learning-abstract-executions.md#conditioning-on-available-inputs-helps-short-forward-searches) | `d28qh-frozen.json`, `d28qh-results.json` | `d28qhcore.py`, `d28qhfix.py`, `d28qhscore.py` |
| [Charging for planning](../hypotheses/traced-learning-abstract-executions.md#more-search-beats-the-planner-after-charging-for-it) | `d28qi-training.json`, `d28qi-frozen.json`, `d28qi-results.json` | `d28qifit.py`, `d28qientry.py`, `d28qigrid.py`, `d28qiscore.py` |
| [Learning when a call cannot finish](../hypotheses/learning-when-a-call-cannot-finish.md#a-single-item-can-rule-out-a-final-call) | `d28qk-frozen.json`, `d28qk-results.json`, `d28qk-undocheck.json` | `d28qkcore.py`, `d28qkgrid.py`, `d28qkscore.py` |
| [Replacing the tree with read counts](../hypotheses/traced-learning-abstract-executions.md#counting-reads-leaves-little-of-the-planning-gain) | `d28qj-frozen.json`, `d28qj-results.json` | `d28qjcore.py`, `d28qjgrid.py`, `d28qjscore.py` |
| [Paying for the mismatch table](../hypotheses/learning-when-a-call-cannot-finish.md#remembered-mismatches-improve-forward-search-at-lower-cost) | `d28ql-results.json`, `d28qlrep-results.json` | `d28qlcore.py`, `d28qlentry.py`, `d28qlgrid.py`, `d28qlscore.py`, `d28qlrepgrid.py`, `d28qlrepscore.py` |
| [Waiting to look up a state](../hypotheses/learning-when-a-call-cannot-finish.md#waiting-to-look-up-a-state-saves-time-in-forward-search) | `d28qm-results.json`, `d28qmrep-results.json` | `d28qmcore.py`, `d28qmentry.py`, `d28qmgrid.py`, `d28qmscore.py`, `d28qmrepgrid.py`, `d28qmrepscore.py` |
| [Stopping a branch that lost a distinction](../hypotheses/traced-preserving-distinctions.md#a-lost-distinction-rules-out-the-remaining-branch) | `d28qn-results.json`, `d28qn-undofrozen.json` | `d28qnfcore.py`, `d28qnfix.py`, `d28qnscore.py` |
| [Checking the result before expanding a branch](../hypotheses/traced-preserving-distinctions.md#both-search-directions-benefit-from-rejecting-lost-distinctions) | `d28qo-results.json`, `d28qorep-results.json` | `d28qocore.py`, `d28qoentry.py`, `d28qogrid.py`, `d28qoscore.py`, `d28qorepgrid.py`, `d28qorepscore.py` |
| [The reusable typed solver](../hypotheses/traced-preserving-distinctions.md#the-public-solver-preserves-every-search-decision) | `d28qp-frozen.json`, `d28qp-results.json` | `d28qporiginal.py`, `d28qpentry.py`, `d28qpgrid.py`, `d28qpscore.py` |
| [Dropping arguments after a blank](../hypotheses/traced-choosing-arguments.md#easier-questions-help-more-after-a-short-search-misses) | `d28qq-frozen.json`, `d28qq-results.json` | `d28qqcore.py`, `variable_fit.py`, `d28qqgrid.py`, `d28qqscore.py` |
| [With backward search](../hypotheses/traced-choosing-arguments.md#backward-search-leaves-few-blanks-for-smaller-problems) | `d28qr-frozen.json`, `d28qr-results.json` | `d28qrgrid.py`, `d28qrscore.py` |
| [Replacing answers after dropping inputs](../hypotheses/traced-choosing-arguments.md#the-right-replacement-often-reads-entirely-different-inputs) | `d28qs-frozen.json`, `d28qs-results.json` | `d28qsgrid.py`, `d28qsscore.py` |
| [Tracing the work behind competing proposals](../hypotheses/traced-learning-from-search-boundaries.md#tracing-competing-programs-predicts-the-cheaper-search) | `d28qt-frozen.json`, `d28qt-interventions.json`, `d28qt-results.json` | `d28qtprobe.py`, `d28qtgrid.py`, `d28qtapply.py`, `d28qtscore.py` |
| [Pricing the competition](../hypotheses/traced-learning-from-search-boundaries.md#prices-learned-from-competing-programs-help-forward-search) | `d28qu-practice.json`, `d28qu-results.json` | `d28quprobe.py`, `d28qufirst.py`, `d28qufit.py`, `d28qugrid.py`, `d28quscore.py` |
| [With the stronger solver](../hypotheses/traced-learning-from-search-boundaries.md#the-correction-also-helps-the-stronger-solver) | `d28qv-frozen.json`, `d28qv-results.json` | `d28qvgrid.py`, `d28qvscore.py` |
| [Counting actual calls on verified problems](../hypotheses/traced-learning-from-search-boundaries.md#simple-estimates-miss-much-of-the-improvement-from-observed-calls) | `d28qw-frozen.json`, `d28qw-results.json` | `d28qwfit.py`, `d28qwgrid.py`, `d28qwscore.py` |
| [Brief observations on all practice](../hypotheses/traced-learning-from-search-boundaries.md#brief-searches-on-every-problem-keep-most-of-the-improvement) | `d28qx-verified-results.json`, `d28qx-frozen.json` | `d28qxfix.py`, `d28qxfit.py`, `d28qxgrid.py`, `d28qxcorrect.py` |
| [Charging for brief observations](../hypotheses/traced-learning-from-search-boundaries.md#brief-observations-still-cost-too-much) | `d28qy-results.json`, `d28qy-every.json` | `d28qylib.py`, `d28qyfit.py`, `d28qygrid.py`, `d28qyscore.py`, `d28qysens.py` |
| [Pooling observations across similar operations](../hypotheses/traced-learning-from-search-boundaries.md#argument-count-predicts-competition-better-than-price-alone) | `d28qz-results.json`, `d28qz-frozen.json` | `d28qzfit.py`, `d28qzgrid.py`, `d28qzscore.py` |
| [Accounting for reads in expression trees](../hypotheses/traced-pricing-tree-inputs.md#a-smaller-input-charge-helps-at-the-shorter-limit) | `d28ra-results.json`, `d28ra-frozen.json` | `d28racore.py`, `d28ragrid.py`, `d28rascore.py` |
| [Timing the read charge](../hypotheses/traced-pricing-tree-inputs.md#both-price-rules-fit-on-median-time) | `d28rb-results.json`, `d28rb-frozen.json` | `d28rbentry.py`, `d28rbfit.py`, `d28rbcell.sh`, `d28rbgrid.py`, `d28rbscore.py` |
| [Confirming prices on training tune](../hypotheses/traced-pricing-tree-inputs.md#only-the-learned-surcharge-qualifies-on-training-tune) | `d28rc-results.json`, `d28rc-frozen.json` | `d28rcgrid.py`, `d28rcscore.py` |
| [Charging for the surcharge on reused dev](../hypotheses/traced-pricing-tree-inputs.md#the-surcharge-ties-the-original-learner-on-reused-dev) | `d28rd-results.json`, `d28rd-frozen.json` | `d28rdgrid.py`, `d28rdscore.py`, `d28rcgrid.py`, `d28rcscore.py` |
| [Restarting from promising values](../hypotheses/learning-where-to-restart-search.md#restarting-helps-on-long-paths-but-falls-short-overall) | `d28rf-results.json`, `d28rf-frozen.json` | `d28rfcore.py`, `d28rfgrid.py`, `d28rfscore.py` |
| [Counting possible programs](../hypotheses/traced-learning-from-search-boundaries.md#counting-possible-programs-nearly-matches-executing-them) | `d28rg-frozen.json`, `d28rg-results.json` | `d28rgcore.py`, `d28rggrid.py`, `d28rgscore.py` |
| [Paying to count programs](../hypotheses/traced-learning-from-search-boundaries.md#counting-costs-less-than-observing-but-extra-search-catches-up) | `d28rh-training.json`, `d28rh-frozen.json`, `d28rh-results.json`, `d28rh-every.json` | `d28rhfit.py`, `d28rhgrid.py`, `d28rhscore.py`, `d28rhsens.py` |
| [Conditioning prices on available choices](../hypotheses/action-prices-and-available-choices.md#local-prices-hurt-on-input-types-and-tie-on-output-types) | `d28ri-frozen.json`, `d28ri-results.json` | `d28ricore.py`, `d28rigrid.py`, `d28riscore.py` |
| [Learning what examples share](../hypotheses/learning-from-what-examples-share.md#the-direction-shared-by-examples-predicts-successful-operations) | `d28rj-results.json` | `d28rjcore.py`, `d28rjgrid.py` |
| [Testing the summary in search](../hypotheses/learning-from-what-examples-share.md#better-action-prediction-did-not-improve-live-search) | `d28rk-frozen.json`, `d28rk-results.json` | `d28rkgrid.py`, `d28rkscore.py` |
| [Transferring the summary](../hypotheses/learning-from-what-examples-share.md#the-prediction-gain-depends-on-which-learner-uses-it) | `d28rl-results.json` | `d28rlgrid.py` |
| [Keeping earlier examples](../hypotheses/learning-by-refitting-search-prices.md#better-forecasts-and-fewer-solutions-on-both-streams) | `d28rm-frozen.json`, `d28rm-results.json` | `d28rmcore.py`, `d28rmgrid.py`, `d28rmscore.py` |
| [Swapping training histories](../hypotheses/learning-by-refitting-search-prices.md#what-the-forecast-got-right-and-the-search-got-wrong) | `d28rn-frozen.json`, `d28rn-results.json` | `d28rngrid.py`, `d28rnscore.py` |
| [Splitting the stack predictions](../hypotheses/learning-by-refitting-search-prices.md#the-logistic-fit-still-works-well-on-stack-programs) | `d28ro-frozen.json`, `d28ro-results.json` | `d28rogrid.py`, `d28roscore.py` |
| [Fitting for a search budget](../hypotheses/learning-for-a-search-budget.md#a-mixture-helps-at-the-shortest-limit) | `d28rp-results.json`, `d28rpcheck-accuracy.json` | `d28rpcore.py`, `d28rpgrid.py`, `d28rpscore.py`, `d28rpcheck.py` |
| [Charging for the budget loss](../hypotheses/learning-for-a-search-budget.md#the-short-search-gain-survives-whole-job-timing) | `d28rq-results.json`, `d28rq-every.json` | `d28rqopt.py`, `d28rqfit.py`, `d28rqgrid.py`, `d28rqscore.py`, `d28rqsens.py` |
| [Matching the weights](../hypotheses/learning-for-a-search-budget.md#static-weights-recover-nearly-all-the-gain) | `d28rr-results.json` | `d28rrcore.py`, `d28rrgrid.py`, `d28rrscore.py` |
| [Predicting whole program sketches](../hypotheses/learning-the-shape-of-a-solution.md#repeated-sketches-recover-familiar-answers-early) | `d28rs-results.json`, `d28rs-frozen.json` | `d28rslib.py`, `d28rsgrid.py`, `d28rsscore.py` |
| [Checking practice weights on tune](../hypotheses/learning-for-a-search-budget.md#the-short-search-gain-does-not-transfer-to-training-tune) | `d28rt-results.json`, `d28rt-frozen.json` | `d28rtfit.py`, `d28rtgrid.py`, `d28rtscore.py` |
| [Missing program structures](../hypotheses/learning-the-shape-of-a-solution.md#the-missing-structures-matter-more-than-input-names) | `d28ru-results.json` | `d28rugrid.py` |
| [Generating a tree from the goal](../hypotheses/learning-the-shape-of-a-solution.md#learning-to-generate-the-tree-helps-before-filling-the-holes) | `d28rv-results.json`, `d28rv-frozen.json` | `d28rvgrid.py`, `d28rvfix.py`, `d28rvlib.py`, `d28rvcpp.cpp`, `d28rvscore.py` |
| [Two prices in the combined solver](../hypotheses/traced-learning-when-to-finish.md#blending-roles-saves-executions-on-excluded-sources) | `d28rw-results.json` | `d28rwcost.py`, `d28rwrerun.py`, `d28rwgrade.py` |
| [Penalties from repeatable updates](../hypotheses/traced-learning-a-basis.md#better-forecasts-from-agreement-and-more-short-solves-from-a-constant-penalty) | `d28rx-results.json` | `d28rxcore.py`, `d28rxgrid.py`, `d28rxscore.py` |
| [Doubling the penalty at 10k](../hypotheses/traced-learning-a-basis.md#penalty-32-passes-the-short-comparison-on-excluded-sources) | `d28rz-results.json`, `d28rz-every.json` | `d28rzgrid.py`, `d28rzscore.py`, `d28rzsens.py` |
| [Local references in search](../hypotheses/traced-learning-when-to-reuse-a-value.md#reusing-a-value-reaches-familiar-answers) | `d28ry-results.json` | `d28rycore.py`, `d28rygrid.py`, `d28ryscore.py` |
| [Transfer of a stronger penalty](../hypotheses/traced-learning-a-basis.md#the-short-gain-reverses-on-training-tune) | `d28sa-results.json` | `d28sagrid.py`, `d28sascore.py` |
| [Replay from competing programs](../hypotheses/learning-to-replay-search-decisions.md#repricing-predicts-outcomes-but-misses-close-decisions-between-policies) | `d28sb-results.json`, `d28sb-audit.json` | `d28sbfix.py`, `d28sbbalance.py`, `d28sbscore.py` |
| [Choose searches to repeat](../hypotheses/learning-which-searches-to-repeat.md#old-grades-and-execution-counts-suffice-for-active-evaluation) | `d28sc-results.json` | `d28sclib.py`, `d28scgrid.py`, `d28scscore.py` |
| [Sampling on typed chains](../hypotheses/learning-which-searches-to-repeat.md#the-selection-rule-transfers-to-typed-chains) | `d28sd-results.json` | `d28sdgrid.py`, `d28sdvariance.py`, `d28sdfix.py` |
| [Balancing the cost of comparisons](../hypotheses/learning-which-searches-to-repeat.md#ordering-by-past-work-stabilizes-actual-work) | `d28se-results.json` | `d28segrid.py`, `d28sepivot.py` |
| [Live cost of comparing policies](../hypotheses/learning-which-searches-to-repeat.md#comparing-new-solvers-costs-less-for-the-precision) | `d28sf-frozen.json`, `d28sf-results.json` | `d28sfgrid.py`, `d28sffix.py` |
| [Choosing a challenger](../hypotheses/learning-which-answer-to-challenge.md#repricing-the-first-answer-finds-cheaper-disagreements) | `d28sg-frozen.json`, `d28sg-results.json` | `d28sggrid.py`, `d28sgfix.py` |
| [Comparing answers at common prices](../hypotheses/learning-which-answer-to-challenge.md#the-choice-improves-only-on-shorter-programs) | `d28sh-frozen.json`, `d28sh-results.json` | `d28shgrid.py`, `d28shscore.py` |
| [Review without another fit](../hypotheses/learning-which-answer-to-challenge.md#the-same-learner-seldom-corrects-itself-by-changing-advice) | `d28si-frozen.json`, `d28si-results.json` | `d28sigrid.py`, `d28siscore.py` |
| [Combining anonymous answers](../hypotheses/learning-a-basis-of-answers.md#position-reveals-a-hidden-branch-but-arithmetic-transfers-better) | `d28sj-frozen.json`, `d28sj-results.json` | `d28sjcore.py`, `d28sjgrid.py`, `d28sjscore.py` |
| [Checking cached mismatches](../hypotheses/learning-which-call-is-unnecessary.md#cached-counterexamples-usually-leave-the-call-necessary) | `d28sk-results.json`, `d28sk-practice.rows.jsonl` | `d28skgrid.py`, `d28skwatch.hpp`, `d28skcreate.py` |
| [Checking only priorities](../hypotheses/learning-which-solutions-to-verify.md#feedback-helps-decide-when-to-use-an-invention) | `d28sl-frozen.json`, `d28sl-results.json` | `d28slgrid.py`, `d28slscore.py` |
| [Choosing influential grades](../hypotheses/learning-which-solutions-to-verify.md#finding-influential-mistakes-does-not-improve-solving) | `d28sm-results.json`, `d28sm-frozen.json` | `d28smcore.py`, `d28smgrid.py`, `d28smscore.py` |
| [Pooling success counts by action](../hypotheses/learning-from-aggregate-feedback.md#overlapping-groups-teach-more-than-a-random-subset-of-grades) | `d28sn-feedback.json`, `d28sn-results.json` | `d28snteach.py`, `d28sncore.py`, `d28sngrid.py`, `d28snscore.py` |
| [Compressing successful action totals](../hypotheses/learning-from-aggregate-feedback.md#compressed-individual-grades-narrow-the-gap) | `d28so-results.json`, `d28so-feedback.json`, `d28sp-results.json` | `d28socore.py`, `d28sogrid.py`, `d28soscore.py`, `d28spgrid.py`, `d28spscore.py` |
| [Learning from exceptions across examples](../hypotheses/learning-from-exceptions-across-examples.md#keeping-the-extremes-loses-longer-solutions) | `d28sq-results.json`, `d28sq-frozen.json` | `d28sqdata.py`, `d28sqrepeat.py`, `d28sqscore.py` |
| [Testing which prices depend on one example](../hypotheses/learning-from-exceptions-across-examples.md#sensitivity-does-not-single-out-a-better-operation) | `d28sr-results.json`, `d28sr-frozen.json` | `d28srcore.py`, `d28srgrid.py`, `d28srscore.py` |
| [Learning from unreliable callers](../hypotheses/learning-from-unreliable-callers.md#other-callers-prevent-a-mistaken-commitment-from-spreading) | `d28ss-results.json`, `d28ss-frozen.json`, `d28ss-key.json` | `d28ssteach.py`, `d28sscore.py`, `d28sslearn.py`, `d28ssverify.py` |
| [Comparing guesses at equal coverage](../hypotheses/learning-from-unreliable-callers.md#a-simple-vote-recovers-more-when-every-program-needs-a-guess) | `d28st-results.json`, `d28st-frozen.json` | `d28stlearn.py`, `d28stscore.py` |
| [Reconsidering one function at a time](../hypotheses/learning-from-unreliable-callers.md#reconsidering-one-function-at-a-time-repairs-most-clear-mistakes) | `d28su-results.json`, `d28su-frozen.json` | `d28sucore.py`, `d28sulearn.py`, `d28suscore.py` |
| [Checking each guess on new lessons](../hypotheses/learning-from-unreliable-callers.md#one-revision-works-on-new-lessons-at-a-quarter-of-the-matching-work) | `d28sv-results.json`, `d28sv-frozen.json`, `d28sv-key.json` | `d28svteach.py`, `d28svlearn.py`, `d28svscore.py` |
| [Testing one replacement on the costly lessons](../hypotheses/learning-from-unreliable-callers.md#try-one-change-when-full-matching-costs-too-much) | `d28sw-results.json`, `d28sw-frozen.json` | `d28swcore.py`, `d28swcall.cpp`, `d28swlearn.py`, `d28swscore.py` |
| [Timing the learner from raw examples](../hypotheses/learning-from-unreliable-callers.md#full-learning-costs-less-with-a-short-initial-search) | `d28sx-results.json`, `d28sx-bills.json` | `d28sxfit.py`, `d28sxgrid.py`, `d28sxscore.py` |
| [Repeated changes with no initial matching](../hypotheses/learning-from-unreliable-callers.md#repeated-corrections-can-replace-the-initial-search) | `d28sz-results.json`, `d28sz-frozen.json` | `d28szcore.py`, `d28szlearn.py`, `d28szscore.py` |
| [Teaching search from one desired pair](../hypotheses/learning-from-unreliable-callers.md#better-guesses-help-solve-new-requests) | `d28sy-results.json`, `d28sy-trained.json`, `d28sy-frozen.json` | `d28syfit.py`, `d28sygrid.py`, `d28syscore.py` |
| [Time saved by repeating changes](../hypotheses/learning-from-unreliable-callers.md#dropping-the-initial-search-saves-another-61-on-all-lessons) | `d28ta-results.json`, `d28ta-bills.json` | `d28tafit.py`, `d28tagrid.py`, `d28tascore.py` |
| [One desired example at full cost](../hypotheses/learning-from-unreliable-callers.md#at-full-cost-the-clearest-benefit-is-fewer-wrong-answers) | `d28tc-bills.json`, `d28tc-results.json` | `d28tcpractice.py`, `d28tcteach.py`, `d28tclearn.py`, `d28tcgrid.py`, `d28tcscore.py` |
| [Recover Python functions through pass or fail](../hypotheses/learning-shared-functions-from-tests.md#opaque-python-tests-can-teach-the-functions-inside-them) | `d28tb-results.json`, `d28tb-frozen.json` | `d28tbteach.py`, `d28tblearn.py`, `d28tbfit.py`, `d28tbscore.py` |
| [Reinvesting after imperfect practice](../hypotheses/learning-from-unreliable-callers.md#repeated-corrections-beat-longer-search-after-reinvesting-the-savings) | `d28td-results.json`, `d28td-bills.json` | `d28tdgrid.py`, `d28tdscore.py` |
| [Check only changes suggested by failures](../hypotheses/learning-shared-functions-from-tests.md#passing-tests-can-veto-changes-without-considering-all-proposals) | `d28te-results.json`, `d28te-frozen.json` | `d28tecore.py`, `d28telearn.py`, `d28tescore.py` |
| [Share calls between Python tests](../hypotheses/learning-shared-functions-from-tests.md#sharing-candidate-results-pays-off-when-lessons-conflict) | `d28tf-results.json`, `d28tf-bills.json` | `d28tfgrid.py`, `d28tfentry.py`, `d28tfscore.py` |
| [Look inside the operations](../hypotheses/traced-specializing-execution.md#loop-bodies-predict-more-of-the-next-job-than-operation-names) | `d28tg-results.json`, `d28tg-measured.json` | `d28tggrid.py`, `d28tgcreate.py`, `d28tgprofile.hpp`, `d28tgscore.py` |
| [Compile shared loop bodies](../hypotheses/traced-specializing-execution.md#translating-every-supported-loop-saves-time-without-profiling) | `d28th-results.json`, `d28th-build.json` | `d28thgrid.py`, `d28thlower.py`, `d28thcode.hpp`, `d28thcheck.cpp` |
| [Reinvest after compiling loops](../hypotheses/traced-specializing-execution.md#faster-loops-save-a-tenth-of-the-full-job-at-the-original-limit) | `d28ti-frozen.json`, `d28ti-results.json` | `d28tigrid.py`, `d28tibuild.py`, `d28tilower.py`, `d28tiscore.py` |
| [Reuse the loop compiler on dev](../hypotheses/traced-specializing-execution.md#on-reused-dev-the-faster-learner-keeps-the-same-successes) | `d28tk-frozen.json`, `d28tk-results.json` | `d28tkgrid.py`, `d28tkverify.py`, `d28tigrid.py` |
| [Translate exact programs during search](../hypotheses/traced-specializing-execution.md#translating-exact-programs-at-runtime-saves-little) | `d28tj-build.json`, `d28tj-results.json` | `d28tjbuild.py`, `d28tjcode.hpp`, `d28tjgrid.py` |
| [Remember choices after discarding tests](../hypotheses/learning-which-changes-to-remember.md#a-margin-beats-the-full-table-on-unreliable-tests) | `d28tl-frozen.json`, `d28tl-results.json` | `d28tlcore.py`, `d28tlgrid.py`, `d28tlscore.py` |
| [Pass captured data to shared code](../hypotheses/traced-specializing-execution.md#sharing-code-across-captured-values-repays-translation) | `d28tn-build.json`, `d28tn-results.json` | `d28tnbuild.py`, `d28tncode.hpp`, `d28tngrid.py` |
| [Replay tests of uncertain functions](../hypotheses/learning-which-changes-to-remember.md#replaying-tests-of-uncertain-functions-improves-recovery) | `d28to-frozen.json`, `d28to-results.json` | `d28tocore.py`, `d28togrid.py`, `d28toscore.py` |
| [Repeat selective replay on fresh observations](../hypotheses/learning-which-changes-to-remember.md#replay-gains-repeat-but-the-credit-for-uncertainty-does-not) | `d28tq-frozen.json`, `d28tq-results.json` | `d28tqteach.py`, `d28tqcore.py`, `d28tqgrid.py`, `d28tqscore.py` |
| [Enable translation in the public solver](../hypotheses/traced-specializing-execution.md#the-public-loop-compiler-saves-time-even-after-a-build) | `d28tp-results.json`, `d28tp-verified.json` | `d28tpbuild.py`, `d28tpgrid.py`, `d28tprepeat.py`, `d28tpverify.py` |
| [Transfer replay to stack programs](../hypotheses/learning-which-changes-to-remember.md#on-stack-programs-replaying-tests-of-individual-functions-matches-keeping-all-tests) | `d28tm-results.json` | `d28tmgrid.py`, `d28tmscore.py` |
| [Use the public Python learner](../hypotheses/learning-which-changes-to-remember.md#the-public-python-learner-reproduces-the-stored-choices-and-work) | `d28ts-results.json` | `d28tsgrid.py` |
| [Separate memory for replay and price training](../hypotheses/learning-which-changes-to-remember.md#a-good-memory-for-testing-is-a-poor-sample-for-teaching-search) | `d28tr-frozen.json`, `d28tr-results.json` | `d28trrun.py`, `d28trfit.py`, `d28trgrid.py`, `d28trscore.py` |
| [Count different uses of an operation](../hypotheses/traced-pricing-by-variety-of-use.md#different-surrounding-programs-do-not-improve-the-prior) | `d28tu-frozen.json`, `d28tu-results.json` | `d28tugrid.py`, `d28tuscore.py` |
| [Fit before assigning meanings](../hypotheses/learning-a-plan-before-its-functions.md#better-functions-improve-a-frozen-search-policy) | `d28tt-plans.json`, `d28tt-names.json`, `d28tt-results.json` | `d28ttplan.py`, `d28ttnames.py`, `d28ttbind.py`, `d28ttgrid.py`, `d28ttscore.py` |
| [Paying for a frozen policy](../hypotheses/learning-a-plan-before-its-functions.md#the-frozen-policy-beats-longer-search-on-the-full-bill) | `d28tv-bills.json`, `d28tv-results.json` | `d28tvgrid.py`, `d28tvscore.py` |
| [Three bits per weight](../hypotheses/learning-a-plan-before-its-functions.md#three-bits-per-weight-save-a-third-of-the-compressed-archive) | `d28tw-plans.json`, `d28tw-ledgers.json`, `d28tw-results.json` | `d28twpack.py`, `d28twwhere.py`, `d28twgrid.py`, `d28twscore.py` |
| [Public symbolic planner](../hypotheses/learning-a-plan-before-its-functions.md#the-public-planner-reproduces-both-complete-and-partial-assignments) | `d28ty-policies.json`, `d28ty-results.json` | `d28tyfit.py`, `d28tycheck.py` |
| [Which functions to ask about](../hypotheses/learning-a-plan-before-its-functions.md#a-plan-can-tell-the-learner-which-names-to-ask-about) | `d28tx-questions.json`, `d28tx-answers.json`, `d28tx-results.json` | `d28txask.py`, `d28txanswer.py`, `d28txfix.py`, `d28txscore.py` |
| [Pricing the parts of a function](../hypotheses/traced-pricing-dependencies.md#the-same-credit-loses-ground-when-every-operation-is-known) | `d28tz-frozen.json`, `d28tz-results.json` | `d28tzgrid.py`, `d28tzentry.py`, `d28tzscore.py` |
| [Learning through branches](../hypotheses/learning-shared-functions-from-tests.md#one-implementation-can-teach-two-roles-in-a-loop) | `d28ua-sources.json`, `d28ua-frozen.json`, `d28ua-results.json` | `d28uateach.py`, `d28ualearn.py`, `d28uascore.py` |
| [Learning which names to specialize](../hypotheses/learning-shared-functions-from-tests.md#a-small-penalty-for-specialization-works-when-some-functions-change) | `d28ub-frozen.json`, `d28ub-results.json` | `d28ubteach.py`, `d28ublearn.py`, `d28ubscore.py` |
| [Reusing earlier implementations](../hypotheses/learning-shared-functions-from-tests.md#starting-from-the-earlier-language-beats-charging-per-split) | `d28uc-periods.json`, `d28uc-frozen.json`, `d28uc-results.json` | `d28ucteach.py`, `d28uclearn.py`, `d28ucfix.py` |
| [Sharing to break ties](../hypotheses/learning-shared-functions-from-tests.md#reuse-breaks-ties-across-domains) | `d28ue-frozen.json`, `d28ue-results.json` | `d28uefit.py`, `d28uescore.py` |
| [Simple tests first](../hypotheses/learning-shared-functions-from-tests.md#starting-from-simple-tests-saves-work-and-loses-some-programs) | `d28uf-frozen.json`, `d28uf-results.json` | `d28uflearn.py`, `d28ufscore.py` |
| [Paired Python function learner](../hypotheses/learning-shared-functions-from-tests.md#public-paired-inference-reproduces-every-choice) | `d28ud-frozen.json`, `d28ud-results.json` | `d28udpublic.py`, `experiments/function_tests.py` |
| [Limiting intermediate sizes](../hypotheses/traced-learning-the-size-of-a-computation.md#limiting-intermediates-removes-useful-programs) | `d28ug-results.json` | `d28uglearn.py`, `d28uggrid.py`, `d28ugscore.py` |
| [Learning a distance between requests](../hypotheses/learning-how-to-read-search-memory.md#better-predictions-fail-to-identify-the-best-search) | `d28uh-results.json` | `d28uhlayer.py`, `d28uhgrid.py`, `d28uhscore.py` |
| [Retrieving old programs without the conditional model](../hypotheses/learning-how-to-read-search-memory.md#retrieval-loses-on-excluded-program-sources) | `d28ui-results.json` | `d28uilayer.py`, `d28uigrid.py`, `d28uiscore.py` |
| [Replacing the memory with decision trees](../hypotheses/learning-how-to-read-search-memory.md#a-more-expensive-summary-misses-the-average-target) | `d28uj-results.json` | `d28ujlayer.py`, `d28ujfit.py`, `d28ujgrid.py`, `d28ujscore.py` |
| [Looking just beyond the first match](../hypotheses/traced-search-for-disagreement.md#a-short-continuation-finds-useful-alternatives) | `d28uk-results.json` | `d28ukshadow.py`, `d28ukgrid.py`, `d28ukgrade.py`, `d28ukscore.py` |
| [Judging which inputs to ignore](../hypotheses/traced-search-for-disagreement.md#practice-errors-improve-the-preference-but-only-reach-a-tie) | `d28ul-results.json` | `d28ulgrid.py`, `d28ulscore.py` |
| [Learning the value of switching programs](../hypotheses/traced-search-for-disagreement.md#the-selector-trained-on-harmless-changes-switches-too-often) | `d28um-results.json` | `d28umcore.py`, `d28umpick.py`, `d28umscore.py` |
| [Practicing changes on unfamiliar sources](../hypotheses/traced-search-for-disagreement.md#the-learner-needs-a-different-balance-of-repairs-and-spoils) | `d28un-results.json` | `d28unfix.py`, `d28ungrade.py`, `d28unpick.py`, `d28unscore.py` |
| [Keep replies across requests](../hypotheses/learning-what-to-ask-once.md#remembering-replies-narrows-the-advantage-of-choosing-questions) | `d28uo-results.json`, `d28uo-unions.json` | `d28uoask.py`, `d28uoanswer.py`, `d28uogrid.py`, `d28uoscore.py`, `d28uocost.py` |
| [Share credit among descriptions](../hypotheses/learning-from-several-descriptions-of-one-program.md#summing-descriptions-improves-prediction-more-than-search) | `d28up-learn.json`, `d28up-results.json` | `d28upcore.py`, `d28upgrid.py`, `d28updeploy.py`, `d28upscore.py` |
| [Learn names from callers on demand](../hypotheses/learning-what-to-ask-once.md#demand-per-cost-learns-useful-names-early) | `d28uq-results.json`, `d28uq-frozen.json` | `d28uqone.cpp`, `d28uqgrid.py`, `d28uqscore.py` |
| [Testing ordinary Python functions](../hypotheses/learning-what-to-ask-once.md#learning-on-demand-transfers-to-python-functions) | `d28us-frozen.json`, `d28us-results.json` | `d28usteach.py`, `d28usactive.py`, `d28uslearn.py`, `d28usscore.py` |
| [Solving with functions learned on demand](../hypotheses/learning-what-to-ask-once.md#learning-the-requested-functions-helps-search-early) | `d28ur-results.json`, `d28ut-results.json` | `d28urmore.py`, `d28urasks.py`, `d28urgrid.py`, `d28urscore.py`, `d28utrun.py` |
| [Compiling callers too](../hypotheses/traced-specializing-execution.md#compiling-callers-narrowly-misses-on-elapsed-time) | `d28uu-build.json`, `d28uu-frozen.json`, `d28uu-results.json` | `d28uubuild.py`, `d28uugrid.py`, `d28uuscore.py` |
| [Recheck leading implementations](../hypotheses/learning-what-to-ask-once.md#concentrating-tests-on-leaders-improves-identification) | `d28uv-frozen.json`, `d28uv-results.json` | `d28uvgrid.py`, `d28uvone.cpp`, `d28uvscore.py` |
| [Checking Python guesses twice](../hypotheses/learning-what-to-ask-once.md#confirmation-costs-too-much-coverage-in-python) | `d28ux-frozen.json`, `d28ux-results.json` | `d28uxactive.py`, `d28uxlearn.py`, `d28uxscore.py` |
| [Solving with confirmed guesses](../hypotheses/learning-what-to-ask-once.md#confirming-guessed-functions-improves-search-on-the-stack) | `d28uw-frozen.json`, `d28uw-results.json` | `d28uwasks.py`, `d28uwgrid.py`, `d28uwscore.py` |
| [Use tentative answers without teaching them](../hypotheses/learning-what-to-ask-once.md#using-tentative-guesses-helps-a-little-on-both-machines) | `d28uy-results.json`, `d28uz-results.json` | `d28uygrid.py`, `d28uyscore.py`, `d28uzlearn.py`, `d28uzscore.py` |
| [Spend the typed calls on search](../hypotheses/learning-what-to-ask-once.md#spending-the-calls-on-python-search-beats-learning-names) | `d28va-prepared.json`, `d28va-frozen.json`, `d28va-results.json` | `d28vashow.py`, `d28valearn.py`, `d28vagrid.py`, `d28vascore.py` |
| [Predict the total use of an interface](../hypotheses/learning-which-type-of-call.md#predicting-the-totals-qualifies-on-short-stack-search-alone) | `d28vb-results.json`, `d28vc-results.json` | `d28vbcore.py`, `d28vbgrid.py`, `d28vclearn.py`, `d28vcgrid.py` |
| [Check the forecast on excluded sources](../hypotheses/learning-which-type-of-call.md#separate-type-forecasts-lose-on-excluded-stack-sources) | `d28vd-results.json` | `d28vdgrid.py`, `d28vdcell.sh`, `d28vdscore.py` |
| [Repeat the tests with the public learner](../hypotheses/learning-what-to-ask-once.md#public-confirmation-matches-both-languages) | `d28ve-results.json`, `d28ve-python.json` | `d28vegrid.py`, `d28vepy.py`, `d28vetrace.py` |
| [Test combinations only after solo tests](../hypotheses/learning-what-to-ask-once.md#joint-tests-help-little-even-with-the-unused-calls) | `d28vf-results.json` | `d28vfgrid.py`, `d28vfcombo.cpp`, `d28vfscore.py` |
| [Give tied choices a share of search](../hypotheses/learning-to-use-uncertain-functions.md#even-a-tied-vote-improves-stack-synthesis) | `d28vg-checked.json`, `d28vg-results.json` | `d28vgasks.py`, `d28vggrid.py`, `d28vgproof.py`, `d28vgscore.py` |
| [Carry unused Python calls forward](../hypotheses/learning-to-use-uncertain-functions.md#carry-spare-python-calls-into-search) | `d28vh-results.json` | `d28vhgrid.py`, `d28vhscore.py` |
| [Use the public planner with ties](../hypotheses/learning-to-use-uncertain-functions.md#the-public-planner-reproduces-every-vote-and-price) | `d28vi-results.json`, `d28vi-python.json` | `d28vigrid.py`, `d28vipy.py`, `d28vetrace.py` |
| [Cache integer identities](../hypotheses/traced-specializing-execution.md#caching-integer-identities-does-not-improve-the-compiler) | `d28vj-build.json`, `d28vj-results.json` | `d28vjcreate.py`, `d28vjcheck.cpp`, `d28vjgrid.py`, `d28vjscore.py` |
| [Learn from calls in earlier answers](../hypotheses/learning-names-from-its-own-solutions.md#native-frequencies-improve-python-search-without-buying-more-tests) | `d28vk-frozen.json`, `d28vk-results.json` | `d28vkprepare.py`, `d28vkgrid.py`, `d28vkscore.py` |
| [Learn names from ungraded answers](../hypotheses/learning-names-from-its-own-solutions.md#anonymous-stack-forecasts-can-learn-from-their-own-answers) | `d28vl-results.json` | `d28vlgrid.py`, `d28vlscore.py` |
| [Update from forecast errors](../hypotheses/learning-from-errors-in-call-forecasts.md#better-prediction-of-submitted-calls-with-no-clear-gain-in-solves) | `d28vm-results.json` | `d28vmgrid.py`, `d28vmscore.py` |
| [Shorten the history](../hypotheses/learning-from-errors-in-call-forecasts.md#short-memory-helps-on-repeats-and-loses-the-effect-after-shuffling) | `d28vn-results.json` | `d28vngrid.py`, `d28vnscore.py` |
| [Transfer a change in forecast](../hypotheses/learning-names-from-its-own-solutions.md#keep-the-local-solver-and-transfer-a-change-in-forecast) | `d28vo-results.json` | `d28vogrid.py`, `d28voaudit.py` |
| [Learn from a Python policy on stack](../hypotheses/learning-to-use-a-foreign-policy.md#advice-from-python-helps-short-stack-searches) | `d28vp-results.json` | `d28vpgrid.py`, `d28vpscore.py` |
| [Match forecast concentration](../hypotheses/learning-to-use-a-foreign-policy.md#consistent-random-rankings-compete-with-learned-rankings) | `d28vq-results.json` | `d28vqdeploy.py`, `d28vqscore.py` |
| [Reverse the transfer](../hypotheses/learning-to-use-a-foreign-policy.md#counting-local-python-calls-beats-advice-from-the-stack) | `d28vr-results.json` | `d28vrgrid.py`, `d28vrscore.py` |
| [Remove the donor](../hypotheses/learning-from-search-with-random-features.md#random-features-alone-do-not-reliably-improve-on-counts) | `d28vs-results.json` | `d28vsgrid.py`, `d28vscheck.py` |
| [Correct a prediction after each submission](../hypotheses/learning-to-correct-action-memory.md#small-corrections-help-short-stack-search-but-increase-wrong-answers) | `d28vt-results.json` | `d28vtgrid.py`, `d28vtscore.py` |
| [Use verified calls during practice](../hypotheses/learning-to-correct-action-memory.md#more-verified-practice-successes-fail-to-improve-the-student) | `d28vu-results.json` | `d28vuteach.py`, `d28vucell.sh`, `d28vugrid.py`, `d28vuscore.py` |
| [Separate the effects of changing teachers](../hypotheses/learning-what-makes-a-good-teacher.md#changing-the-library-has-the-most-consistent-cost) | `d28vv-results.json` | `d28vvdeploy.py`, `d28vvcheck.py` |
| [Separate new functions from new prices](../hypotheses/learning-what-makes-a-good-teacher.md#changing-the-price-of-old-actions-explains-most-of-the-loss) | `d28vw-results.json` | `d28vwgrid.py`, `d28vwscore.py` |
| [Credit overlapping functions](../hypotheses/learning-from-overlapping-solutions.md#more-stable-prices-fail-to-improve-the-solver) | `d28vx-results.json` | `d28vxgrid.py`, `d28vxscore.py` |
| [Select functions by predicted use](../hypotheses/traced-conditional-library.md#a-quarter-of-the-library-covers-most-successful-paths) | `d28vy-results.json` | `d28vygrid.py`, `d28vyscore.py` |
| [Grow the library at fixed active capacity](../hypotheses/traced-conditional-library.md#a-fixed-small-selection-limits-the-value-of-a-larger-library) | `d28vz-results.json` | `d28vzgrid.py`, `d28vzscore.py` |
| [Choose the limit by uncertainty](../hypotheses/traced-conditional-library.md#a-fixed-limit-captures-most-of-the-benefit) | `d28wa-results.json` | `d28wagrid.py`, `d28wascore.py` |
| [Try a small language first](../hypotheses/traced-nested-languages.md#the-short-search-accepts-too-many-mistakes) | `d28wb-results.json` | `d28wbgrid.py`, `d28wbscore.py` |
| [Check which answers survive longer search](../hypotheses/traced-nested-languages.md#stable-early-answers-leave-little-work-to-save) | `d28wc-results.json` | `d28wcgrid.py` |
| [Estimate the value of early specialists](../hypotheses/traced-finding-an-output-transformation.md#early-decomposition-has-more-promise-than-an-early-formula) | `d28wd-results.json` | `d28wdgrid.py` |
| [Ask a specialist without restarting](../hypotheses/traced-finding-an-output-transformation.md#pausing-for-a-subquestion-recovers-some-answers) | `d28we-results.json` | `d28welib.py`, `d28weentry.py`, `d28wegrid.py`, `d28wescore.py` |
| [Restrict early formulas](../hypotheses/traced-finding-an-output-transformation.md#a-formula-using-one-computed-value-passes-the-training-screen) | `d28wf-results.json`, `d28wg-results.json` | `d28wfgrid.py`, `d28wfscore.py`, `d28wgtime.py` |
| [Test early completion on reused dev](../hypotheses/traced-finding-an-output-transformation.md#early-completion-trades-away-solves-on-reused-dev) | `d28wh-results.json`, `d28wi-results.json` | `d28whgrid.py`, `d28whscore.py`, `d28wigrid.py`, `d28wiscore.py` |
| [Change practice on fixed requests](../hypotheses/traced-finding-an-output-transformation.md#different-practice-on-identical-requests) | `d28wj-results.json` | `d28wjgrid.py`, `d28wjscore.py` |
| [Balance predicted frequencies](../hypotheses/traced-conserving-action-counts.md#matching-practice-frequencies-makes-unseen-programs-less-likely) | `d28wk-predictive.json`, `d28wk-results.json` | `d28wkgrid.py`, `d28wkpred.py`, `d28wkscore.py` |
| [Weight Python answers by stack agreement](../hypotheses/learning-by-agreement-between-forecasts.md#stronger-prediction-loses-to-counting-on-python) | `d28wm-results.json` | `d28wmfix.py`, `d28wmverify.py` |
| [Transfer by forecast agreement](../hypotheses/learning-by-agreement-between-forecasts.md#similar-python-forecasts-improve-stack-search) | `d28wlr-results.json`, `d28wn-results.json` | `d28wlrgrid.py`, `d28wlrscore.py`, `d28wngrid.py`, `d28wnscore.py` |
| [Paying for forecast agreement](../hypotheses/learning-by-agreement-between-forecasts.md#the-transfer-advantage-narrows-when-fixed-search-gets-the-time-back) | `d28wo-frozen.json`, `d28wo-results.json` | `d28wofit.py`, `d28wocell.py`, `d28wogrid.py`, `d28woscore.py` |
| [Learning from nearby requests](../hypotheses/learning-by-agreement-between-forecasts.md#the-trained-solver-benefits-mainly-on-nearby-related-requests) | `d28wp-frozen.json`, `d28wp-results.json` | `d28wpgrid.py`, `d28wpscore.py` |
| [A ready donor under a fixed budget](../hypotheses/learning-by-agreement-between-forecasts.md#a-ready-donor-improves-the-overall-score-at-the-original-time-budget) | `d28wq-frozen.json`, `d28wq-results.json` | `d28wofit.py`, `d28wqcell.py`, `d28wqgrid.py`, `d28wqscore.py` |
| [Restricting memory to identical inputs](../hypotheses/learning-by-agreement-between-forecasts.md#shared-inputs-explain-only-part-of-the-gain) | `d28wr-frozen.json`, `d28wr-results.json` | `d28wrgrid.py`, `d28wrscore.py` |
| [Matching forecasts to particular solutions](../hypotheses/learning-by-agreement-between-forecasts.md#the-link-to-a-particular-solution-carries-information) | `d28ws-frozen.json`, `d28ws-results.json` | `d28wsgrid.py`, `d28wsscore.py` |
| [Transfer without repeated sources](../hypotheses/learning-by-agreement-between-forecasts.md#removing-repeated-sources-preserves-the-estimate-with-wider-uncertainty) | `d28wt-frozen.json`, `d28wt-results.json` | `d28wtgrid.py`, `d28wtscore.py` |
| [Forecasts versus local features](../hypotheses/learning-by-agreement-between-forecasts.md#the-learned-forecast-beats-signed-relation-features) | `d28wu-frozen.json`, `d28wu-results.json` | `d28wugrid.py`, `d28wuscore.py` |

The `planned-*` scripts are historical drafts. Some have already
run. Inspect existing outputs and the hypothesis record before
running a copy. The [self-generated examples](../hypotheses/traced-learning-without-requests.md)
experiment now has a tracked command, `fragment_run explore` above.
For the frozen comparison see `launch/dev-self-zd.sh` (ungraded),
`launch/dev-self-ze.sh` (corrected student), `launch/zdcost.py` (time)
and `launch/zdpay.py` (audit and paired intervals). The completed
comparison uses `zi-summary.json` and `zi-moves.json`.

| Starting script in `launch/` | Status or associated record |
|---|---|
| `planned-early-ea.sh` | [Early subgoals](../hypotheses/traced-synthesizing-inverses.md#early-questions-save-work-but-miss-the-target-2026-12-25-pacific) |
| `planned-recode-rda.sh` | [Recoding solutions](../hypotheses/traced-recoding-solutions.md) |
| `planned-trial-plan-pla.sh` | [Joint action prices](../hypotheses/traced-joint-actions.md) |
| `planned-bound-prefix-gd.sh` | [Rebinding programs](../hypotheses/traced-program-rebinding.md) |
| `planned-tail-tb.sh` | [Rare function retrieval](../hypotheses/traced-retrieving-rare-functions.md) |
| `planned-pool-test-qe.sh` | [Learning from discarded work](../hypotheses/traced-learning-from-discarded-work.md) |
| `planned-observed-rotation-fc.sh` | [Partial execution joins](../hypotheses/traced-joins-from-partial-executions.md) |
| `planned-inverse-extended-sv.sh` | Optional extension of the older timing comparison beyond 100k |

The [correction learner](../hypotheses/traced-learning-from-corrections.md)
has a tracked command above. See `launch/repair-production-rpar.sh`
and `rpar0-parity.json` for the implementation check,
`rd-pay.json` for the training-cost screen and
`launch/multipass-rr.sh` for re-pricing the earlier student.
The task-independent rules are in `zdx.json`. In the grouped
comparison, `ro00` means stream order 0, excluded fold 0.
A deployment suffix such as `t50-fwd` means 50k attempts with
the forward-trained repair model. An audit with `-first`
in the stem checks the original submissions. The ordinary
training audit checks the final labels. The early private
adapter `launch/repair.py` predates integrated correction.
Use the integrated command for new jobs.

For the [new starting points](../hypotheses/traced-learning-from-discarded-work.md#the-most-predictive-questions-kept-the-inputs-2026-12-25-pacific)
experiment, see `launch/cut-c.sh`, `launch/train-cuts-cvcu.sh`
and the action loss screen in `c-proxy.json`. The
[repeated comparison](../hypotheses/traced-learning-from-discarded-work.md#repeating-the-starting-points-changes-the-cost-decision)
on actual requests missed the threshold to continue.
See `cb-pooled.json` and `launch/cbrepeat.py`.

For prior runs, `launch/watch.py` recorded monotonic elapsed time in
`*.monotonic.json`. Read independent grading audits before scoring.
If changing scripts for an additional run, use fresh output names.

### Solve a typed-list task
```python
from wandering_light.common_functions import basic_fns   # wl-core-v1, 118 functions
from wandering_light.solver import get_solver_by_name
from wandering_light.typed_list import TypedList

solver = get_solver_by_name("bfs", budget=1000, max_depth=3)
result = solver.solve(TypedList([1, 2, 3]), TypedList([3, 5, 7]), basic_fns)
print(result.trajectory)   # TL<int>([1, 2, 3]) -> double, inc -> TL<int>([3, 5, 7])
```
`budget` counts basis-function executions for BFS and candidate programs for
random and LLM solvers; `result.cost` reports what was charged.

#### Keep the differences the answer needs

From the `wandering-light` root, try a typed solver
that can learn even from a search that failed.

```bash
uv run python - <<'PY'
from experiments.typed_evidence import ItemHistory
from experiments.typed_prices import TypedSearch
from wandering_light.common_functions import basic_fns
from wandering_light.typed_list import TypedList

by_name = {fn.name: fn for fn in basic_fns.functions}
solver = TypedSearch([by_name[n] for n in ("dec", "inc")])
rules = solver.rules(int, [1, 1])
history = ItemHistory()
solver.solve(TypedList([4]), TypedList([9]), rules, 1, collect=history)
x, y = TypedList([2, 4]), TypedList([3, 5])
print(solver.solve(x, y, rules, 1, delays=history.compile(), prune_conflicts=True))
# (('inc',), 1)

solver = TypedSearch([by_name[n] for n in ("mod2", "inc")])
x, y = TypedList([1, 3]), TypedList([3, 5])
print(solver.solve(x, y, rules=solver.rules(int, [1, 1]), limit=4, prune_conflicts=True))
# (('inc', 'inc'), 4)
PY
```

* The earlier search learned that decrementing 4
  gives 3. The new answer needs 5. Postpone the
  decrement since using it will require another
  step. Collect successful forward calls in
  `ItemHistory`, then compile once and reuse with
  the same vocabulary. For parallel practice,
  combine histories with `merge` before compiling.
* In the second example, reducing modulo 2 gives
  identical values. No sequence of pure functions
  of one item can make those equal values differ.
  `prune_conflicts` counts the attempt and discards
  the branch. Both options check only ordinary
  integers, booleans, strings and bytes, and
  assume deterministic functions of item values.
* [At matched cost](../hypotheses/traced-preserving-distinctions.md#the-public-solver-preserves-every-search-decision)
  use pruning after practice. Add delays for
  forward search alone. With learned inverses,
  keep just pruning. A stack program can access
  a second argument and recover a lost distinction.

### Run the stack machine
```bash
uv run python -m wandering_light.stack_machine --basis mark-28 "1 [ 1 add ] i"
```
prints the stack, fuel spent and number of legal ops after each step. `[` and
`]` build a quotation and `i` executes it. The CLI defaults to `full-52`.

### Baselines on `stack_pbe_v4`
After fetching the corpus (see Installation):

```bash
uv run python experiments/stack_pbe_baseline.py --backend bfs --budget 10000 --split eval --out bfs_v4_10k.json
uv run python experiments/stack_pbe_baseline.py --backend llm --provider openai --model gpt-5.6-luna --effort high --tasks 40 --out luna_v4_sample40.json
```

`--tasks 40` draws a fixed 40-task sample; omit it for the whole split. Every
candidate is graded on the task's held-out examples, and a program that fits
only the shown ones is counted as memorised, not solved. `--provider ollama`
runs a local model.

## Evaluation

### Typed-list solvers
Run comparable random/BFS baselines on one frozen cohort:

```bash
PYTHONHASHSEED=0 uv run python -m wandering_light.evals.run_evaluation \
  --eval_file=wandering_light/evals/data/random_inputs.py \
  --solver_names='["random","bfs"]' --num_samples=100 --budget=100 \
  --random_path_lengths='[1,2,3,4]' --bfs_max_depth=4 \
  --seeds='[0,1,2,3,4]'
```

Every result reports `wall_clock_seconds` (the primary comparable cost, pinned
to the evaluation host) and `basis_function_executions` (the hardware-independent
diagnostic). Definitions are in [`docs/metrics.md`](metrics.md).
`PYTHONHASHSEED=0` is required by the default solver basis, `wl-core-pyhash-v1`.

To evaluate a trained checkpoint from the Hub or a local directory:
```bash
PYTHONHASHSEED=0 uv run python -m wandering_light.evals.run_evaluation \
  --eval_file=wandering_light/evals/data/random_inputs_500.py \
  --solver_names='["trained_local"]' --budget=1 \
  --model_name=abhishekraok/induction-basicfns-opt125m-sft434k-rl-6k-with-lp
```

To generate a new evaluation file: `uv run python wandering_light/evals/create_data.py --save`.

### Evaluation dashboard
To browse every past `run_evaluation` result:
```bash
uv run streamlit run wandering_light/evals/dashboard.py
```

### Trajectory graph explorer

The primary corpus explorer is a graph-first local web app:

```bash
uv run python -m wandering_light.evals.trajectory_graph_app   # or: uv run wandering-light-graph
```

Open <http://127.0.0.1:8765> (`WANDERING_LIGHT_GRAPH_PORT` changes the port).
The browser keeps the graph and viewport alive, so panning, zooming, selecting,
dragging, and path highlighting do not rerun Python. Python is called only to
index/query a corpus or perform an explicitly bounded graph expansion.

Choose a corpus and let its one-time background SQLite index finish, then click
a task to draw its stored witness. On the canvas:

- drag the background to pan, use the wheel or trackpad to zoom, and drag nodes
  to untangle a local region;
- click a node to inspect its value and highlight a known path from a root;
- click an edge to inspect all basis functions that produce that transition;
- switch from the selected witness to the bounded same-root witness overlay;
- choose a registered function palette and run a capped local expansion to
  inspect candidate tasks, convergence, cycles, parallel functions, and
  self-loops.

Corpus rows are streamed into a disk-backed SQLite index and fetched in cursor
pages; the full corpus is never retained in Python or sent to the browser. A
missing manifest-backed payload can be fetched explicitly from its pinned Hub
revision and is verified against the manifest digests before indexing.

For frontend development, run `npm ci` once in `web/trajectory-graph`,
then `npm run dev`; Vite proxies `/api` to the Python server. `npm run build`
writes the bundled, offline-capable client served by the command above.

The older Streamlit evaluator remains available for its trajectory editor and
solver-run tools:

```bash
PYTHONHASHSEED=0 uv run streamlit run wandering_light/evals/explorer.py
```

### Rollout debugger
Watch the learned-policy beam search on `deep-corpus-v1` one expansion at a time:

```bash
uv run python -m wandering_light.rollout_debugger.cli serve --port 8000
```

It fetches the published policy checkpoint from the Hub on first use (no token
is needed) or takes `--checkpoint DIR`. Keys and what makes the replay
trustworthy are in [its README](../wandering_light/rollout_debugger/README.md).

### Stack debugger
The same instrument for the `mark-28` beam on `stack_pbe_v4`: every shown
example's stack side by side, all 28 ops with the machine's verdict, the
authored witness overlaid, and a play mode that opens `map`, `fold` and `ifte`
into their inner steps:

```bash
uv run python -m wandering_light.stack_debugger.cli serve --port 8010
```

Keys and modes are in [its README](../wandering_light/stack_debugger/README.md).

### Stack machine explorer
[`docs/stack_machine_explorer.html`](stack_machine_explorer.html) is a
keyboard-driven, single-file explorer of the stack machine. Open the file in a
browser, or use the [published copy](https://abhishekraok.github.io/wandering-light/stack-machine/).

## Training

### Semantic program embeddings

Encode stack programs or I/O examples into a shared space and retrieve
programs with `wandering_light.program_embedding.ProgramIndex`. The
[embedding report](../reports/program-embeddings-20261024/README.md) has the API
and historical retrieval results. Previous weights were removed after a training
objective correction. Train with:

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
  uv run python -m wandering_light.program_embedding_train --repo-root . \
  --out checkpoints/embeddings --device cuda
```

### Learned next-op policies
The policies behind the README's results are small encoders trained on witness
prefixes, selected on validation by beam search:

```bash
uv run python experiments/train_rollout_policy.py --output-dir runs/policy --corpus-dir wandering_light/training/data/deep_corpus_v1 --size-arm 90k --device cpu
uv run python experiments/compute_optimal_mark28.py campaign --run-dir runs/mark28 --train-device cpu --devices cpu   # stack_pbe_v4, three size arms
```

The first trains on `deep-corpus-v1` (the script defaults to `v2`); the second
runs the whole `stack_pbe_v4` sweep, and `--help` lists its single stages. The
exact command, seed and checkpoint behind each published number is in that
run's directory under `reports/`.

<details>
<summary>Legacy LLM line: SFT, GRPO and the proposer</summary>

The original line fine-tuned a small causal LM (OPT-125M) to emit function
lists, then ran GRPO with TRL. The scripts remain; the proposer was retired
([why](https://github.com/abhishekraok/wandering-light/issues/27)).

```bash
PYTHONHASHSEED=0 uv run python wandering_light/training/sft.py --no-eval          # quick check, no online evaluation
PYTHONHASHSEED=0 uv run python wandering_light/training/sft.py --full-run         # full dataset; add --task proposer for the proposer
PYTHONHASHSEED=0 uv run python wandering_light/training/rl_grpo.py --batch-size 32 --model-name $SFT_OUTPUT_DIR --full-run --wandb-run-name $NAME
PYTHONHASHSEED=0 uv run python wandering_light/evals/evaluate_proposer.py --model abhishekraok/proposer-basicfns-opt125m-sft2k --solver-model abhishekraok/induction-basicfns-opt125m-longsft
```

The online evaluation and the proposer scorer load `wl-core-pyhash-v1`, which
refuses to run without a fixed `PYTHONHASHSEED`. Evaluate the SFT output with
the `trained_local` command under Evaluation before starting RL; a success rate
between 30 and 70 % leaves GRPO a gradient.
</details>

## Long runs

### Memory cap
A job that executes generated stack programs (policy rollouts, random walks,
search) can grow without bound on little fuel
([stack-machine-quotation-growth (#172)](https://github.com/abhishekraok/wandering-light/issues/172)).
Run it in a capped systemd unit. The cap needs cgroup v2 with the memory
controller reaching your units, so before the first run on a host, read the
limits from inside a unit started the same way:

```bash
systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- \
  sh -c 'cd "/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)" && cat memory.max memory.swap.max'
```

It prints 12884901888 and 0 where the cap holds. Anything else, or an error,
means it does not, and nothing below should be started there.

Give each run a unit name and an output directory of its own, so the run can
be addressed later and an older result cannot pass for its own:

```bash
common=$(git rev-parse --path-format=absolute --git-common-dir) && \
  out="$(dirname "$common")/checkpoints/bfs-1" && mkdir -p "$(dirname "$out")" && mkdir "$out" && \
  systemd-run --user --scope --unit=wl-bfs-1 -p MemoryMax=12G -p MemorySwapMax=0 -- \
  uv run python experiments/stack_pbe_baseline.py --backend bfs --budget 10000 --split eval --out "$out/result.json"
```

`out` is `checkpoints/bfs-1` in the main checkout, also when the command runs
in a git worktree, whose removal would take its own `checkpoints/` along.
Nothing starts if git cannot say where that is, or if the directory already
exists.

`systemctl --user status wl-bfs-1.scope` lists the run's processes and
`systemctl --user stop wl-bfs-1.scope` ends them all. Afterwards
`journalctl --user-unit=wl-bfs-1.scope` says whether the kernel killed one of
them for memory: "A process of this unit has been killed by the OOM killer".
Such a run is incomplete either way. It was this run's cap, and not the
machine running out, if
`journalctl -k | grep 'oom_memcg=[^,]*/wl-bfs-1\.scope,'` finds a line.
Both keep earlier runs too: for a unit name that was used before, add
`--since` with this run's start time. If you cannot read the journal, a run
whose unit is gone has an unknown status, not a clean one.

### Where a run is stuck or slow
When a run stops making progress, read its unit's journal first. If the cap
killed one worker of a `multiprocessing.Pool`, the others wait for it for
ever: that run is incomplete, not slow. A journal you cannot read shows no
entry either, so ask the live unit as well. A count above 0 is a kill:

```bash
cg=$(systemctl --user show wl-bfs-1.scope -p ControlGroup --value)
grep oom_kill "/sys/fs/cgroup${cg:?}/memory.events"
```

[py-spy](https://github.com/benfred/py-spy) reads the call stack of a running
Python process from outside it, so the code needs no change.

**Attach to a run that is already going.** `dump` prints every stack as it is
now; `record` samples the stacks 100 times a second for a while and writes a
profile into the run's directory. The run carries on afterwards.

```bash
uvx py-spy dump --pid 12345 --subprocesses
common=$(git rev-parse --path-format=absolute --git-common-dir) && \
  out="$(dirname "$common")/checkpoints/bfs-1" && test -d "$out" && \
  uvx py-spy record --pid 12345 --subprocesses --duration 60 -o "$out/minute.svg"
```

The pid is the first `python` process that `systemctl --user status` lists
(not `uv`); `--subprocesses` covers its workers. The kernel has to allow it:
`cat /proc/sys/kernel/yama/ptrace_scope` prints `0`, or you run it as
`sudo env "PATH=$PATH" uvx py-spy ...`. Ubuntu's default is `1`, under which a
process may inspect only its own descendants and attaching fails with
"Permission Denied".

**Where attaching is refused**, a run cannot be looked at while it goes.
Under `1`, all it can leave is a profile of the whole run, and only if it
was started under py-spy (under `2` or `3`, not even that):

```bash
common=$(git rev-parse --path-format=absolute --git-common-dir) && \
  out="$(dirname "$common")/checkpoints/bfs-2" && mkdir -p "$(dirname "$out")" && mkdir "$out" && \
  systemd-run --user --scope --unit=wl-bfs-2 -p MemoryMax=12G -p MemorySwapMax=0 -- \
  uvx py-spy record --subprocesses --format raw -o "$out/profile.txt" -- \
  .venv/bin/python experiments/stack_pbe_baseline.py --backend bfs --budget 10000 --split eval --out "$out/result.json" \
  > "$out/run.log" 2>&1
```

It holds its terminal until the run ends. A stuck run that was started
without py-spy has to be stopped (`systemctl --user stop`) and started again
this way. The profile is written when the run ends: it finishes, the cap
kills it, or you interrupt it from another terminal:

```bash
systemctl --user kill --signal=INT wl-bfs-2.scope
```

Wait until `run.log` says "Wrote raw flamegraph data", or until py-spy is no
longer among the unit's processes. Pool workers can outlive the interrupt, so
then end what is left:

```bash
systemctl --user stop wl-bfs-2.scope
```

If the interrupt already ended every process, this answers "not loaded",
which is fine.
An interrupted run is incomplete whatever it wrote. Under py-spy it can be
ended before it saves anything; without, `stack_pbe_baseline.py` for one saves
the tasks finished so far, if any, and marks the file `"partial": true`.

A cap kill does not always leave a profile. py-spy may be the process the
kernel takes. And from systemd 253 a unit is stopped along with the process
it lost, py-spy included, unless it was started with `-p OOMPolicy=continue`
(by systemd's documentation; the runs above were on 249, which keeps the
unit going).

- py-spy exits 0 whatever the run did, and prints "Stopped sampling because
  process exited" after a cap kill too, which leaves no traceback. Judge the
  run by its result file and the journal, never by the exit status.
- Give py-spy `.venv/bin/python` (the environment `uv sync` built), not
  `uv run python`: it gives up on a child that is not Python.
- py-spy writes the profile only after the run has ended, and loses it if
  the directory is missing or if its own output goes into a pipe that has
  closed (`| head`).
- `TERM` (a plain `kill`, `systemctl --user stop`) before the profile is
  written ends py-spy without one.
- The profile adds up the whole run; it is not the last stack. A stall is as
  large a share of its worker as the time spent in it: left for as long again
  as the run took to reach it, it is half.
- Only running threads are sampled. A run that waits (on a lock, a pipe, a
  sleep) leaves hardly any samples; add `--idle` to see where it waits.
- Each sample pauses the run for a moment, and py-spy takes part of a core
  for itself. Leave it off a cell whose clock is the result.

The profile has one line for each distinct call stack, caller first, ending
in the number of samples that had exactly that stack. Print the three
heaviest, a frame to a line, each with its share of all samples:

```bash
common=$(git rev-parse --path-format=absolute --git-common-dir) && out="$(dirname "$common")/checkpoints/bfs-2" && \
  awk '{n[$0] = $NF; t += $NF} END {for (s in n) printf "%d %.1f%% %s\n", n[s], 100 * n[s] / t, s}' "$out/profile.txt" \
  | sort -rn | head -3 | cut -d' ' -f2- | sed 's/;\([^ ]\)/\n\1/g'
```

A stack starts with its `process` frames, the main process and then the
worker. A healthy worker's samples are spread over many stacks. One stuck
inside a single action has most of its samples in one stack, which among
three busy workers was a third of the profile. That stack ends in `run_body`,
`step_raw` and one op's `<lambda>` (through `apply` for an arithmetic op),
and the log shows no task finishing meanwhile. The lambda's line in
`wandering_light/stack_machine.py` is inside the op's definition: `mul` under
`_run_fold` is #172's integer route, `cat` under `_run_dip` its list route.

For a picture of where a slow run's time goes, leave out `--format raw` and
name the file `profile.svg`. py-spy then writes a flame graph, an SVG for a
browser in which a frame's width is its share of the samples.

## Data sources and credits

The code is Apache-2.0. The `behaviours.jsonl` and `pool.jsonl` files under
`reports/world-*` and `reports/distinct-programs-20260926`, and the
`stack-pbe-world-*` datasets on the Hub, contain or are derived from these
public task sets, which keep their own licences. Where adapted, their examples
were extended and their programs re-authored as stack programs.

| Source | Licence |
|---|---|
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) (Google Research) | CC BY 4.0 |
| [CodeARC](https://huggingface.co/datasets/anjiangwei/CodeARC-Problems) | Apache-2.0 |
| [LeetCodeDataset](https://huggingface.co/datasets/newfacade/LeetCodeDataset); problem statements are from LeetCode | Apache-2.0 |
| [BIG-bench `list_functions`](https://github.com/google/BIG-bench/tree/main/bigbench/benchmark_tasks/list_functions); its canary string is kept | Apache-2.0 |
| [DreamCoder list tasks](https://github.com/ellisk42/ec) | MIT |
| LambdaBeam's handwritten tasks, from the [AbstractBeam](https://github.com/jzenkner/AbstractBeam) fork | Apache-2.0 |

`abhishekraok/wandering-light-stack-pbe-traced-v1` on the Hub
(traced-values-dev-set (#207); manifest and card in
`wandering_light/evals/data/stack_pbe_traced_v1/`) holds
tasks derived from MBPP, CodeARC and LeetCodeDataset above and from the two
sets below: the values their reference solutions compute, with a Python
expression that reproduces each. A task's first tag names its source. **The
dataset as a whole is CC BY-NC 4.0, because its KodCode-derived tasks are:
non-commercial use only, with attribution.**

| Source | Licence |
|---|---|
| [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1); solutions and tests written by GPT-4o | CC BY-NC 4.0 |
| [CodeI/O PyEdu, raw](https://huggingface.co/datasets/hkust-nlp/CodeIO-PyEdu-Reasoning-Raw); functions rewritten from public GitHub code | ODC-By |
