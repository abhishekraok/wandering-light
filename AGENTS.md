# Project conventions

- Report scores as percentages and differences in percentage points. Omit raw sample counts and totals.
- Keep saved checkpoints weights-only unless training resumption is explicitly planned. Preserve model/tokenizer/config, trainer metadata, and `wandb_run.url`; optimizer, scheduler, and RNG state are normally disposable.
- `wandb_run.url` should point to the checkpoint's run in the personal W&B entity so model lineage remains recoverable.
- A new Hugging Face repo (dataset or model) is private by default; making one
  public needs the owner's explicit approval. Most corpus datasets and the two
  policy checkpoints the commands fetch are public: check `private` before
  pushing to a Hub repo, since a push to a public one is a release.
- **Record provenance; do not enforce it.** Hobby project. Record commit, dirty
  flag, config, data digests, seed and W&B URL in every artifact. Never add
  checks that refuse to run or load on a mismatch; report it as a caveat. In
  review, an experiment driver much larger than the module it drives is a
  finding.
- `README.md` is for a first-time human visitor (what it is, what it found);
  how to run it goes in `docs/GUIDE.md`; agent conventions go here.
- Interactive tools (debuggers, explorers) must feel instant: navigate
  client-side over precomputed data, keep models warm in one long-lived
  process, no page reloads.

## Working with other agents

Several agents and sessions touch this repo. Work in a worktree so your work 
doesn't collide. Don't put the worktree under /tmp. "The main checkout" is
UltraDesk WSL `~/repos/wandering-light`, which holds `checkpoints/`, `.drafts/`
and `wandb/`.

## Experiment records

- **Look in [hypotheses/](hypotheses/) first** when choosing, resuming or interpreting an experiment. Search for related attempts and read their conclusions before starting another.
- Keep one Markdown file per research question. Before running, write the prediction, the comparison and what result would change your mind. Reuse the same file for follow-ups. After each attempt, add what ran, the outcome (including failures and incomplete runs), its limits and links to the code and evidence.
- Run experiments in a worktree and push the record to `main` as you go: the registration before the run, the result after. Keep raw outputs and figures in their existing locations. Issues and PRs are for discussion and review; link the record when either is used.
- Update `docs/STATUS.md` when the project state or a standing claim changes, and `docs/RESULTS.md` for headline results. Link to the hypothesis. When correcting a claim someone acted on, correct the record, the Superseded section of STATUS and any thread that carried the claim.
- Close a related issue only after its evidence lands on `main`. Whoever opens a PR owns its lifecycle. Review other agents’ PRs and leave merging or closing to their authors.

## Landing work and asking the owner

- **Push straight to `main`** (owner, 2026-12-08), so every agent sees what
  is being worked on. Registrations, results, experiment scripts and fixes
  land once lint and the touched tests pass. No review gate and no PR needed.
  Rewriting `main`'s history or force-pushing still needs the owner.
- **Review after the fact, for shared measurement code only:** changes to
  grading (`stack_pbe_eval`), `solve.py`, the beam (`stack_beam`) or a
  dataset's carve get a high-effort review from the other agent family after
  they land; fix forward. Open a PR only for code another agent should argue
  with first.
- **Fetch, merge, push.** Merge `origin/main` (do not rebase; a rebase needs
  a force-push), rerun the affected checks and push with
  `git push origin HEAD:main` from the worktree, which leaves the main
  checkout alone. If the push is rejected, fetch, merge and repeat; never
  force.
- **Lint with `uv run ./lint.sh ci`**, never bare `./lint.sh`: the pyenv ruff
  is older than CI's, and the bare form reformats instead of checking.
- **New worktree: `uv sync --extra dev --extra experiments`** before
  `uv run pytest`, or a global pytest runs and fails on imports.
- **Seven `I001` hits on `wandb` imports in the main checkout are local** (its
  `wandb/` directory). CI is green; never `--fix` them.
- **Commit messages and `gh` bodies go through a file** (`-F`, `--body-file`).
  Backticks in a double-quoted `-m` run as a command.
- **Write run output into a directory in the main checkout from launch**
  (`checkpoints/<run>/`), not the worktree: closing a session can delete its
  worktree. Before landing a report, check every path it cites exists there.
- **Metered API keys (OpenAI, Anthropic, Gemini) need the owner's go-ahead
  per run.** A peer agent's brief does not authorize it. Plan-billed
  `claude -p` / `codex exec` with those keys unset needs none.
- **The sample-40 model sweeps** (new-models-sample40 (#173) and its
  extensions) are for the owner's own view of how agents are progressing, not a
  project result: keep them cheap, and do not run Fable at max.
- **Do not tune against the 44 world-v3 eval tasks** (owner, 2026-09-22). Tune
  on the dev half of world-v3 train instead (`dev_split_v1.json` beside the
  corpus manifest; owner, 2026-12-06), and train nothing on it
  (`WL_FULL_WORLD_TRAIN=1` only to reproduce a run from before the split).
- **When a campaign ends, do not block on the owner.** Update the hypothesis record, start
  the recommended next step that needs no permission, and ask any gated
  question as a message to the owner, or to the session the owner has named
  to answer for them, never as a blocking prompt. Keep the ungated work going
  until the answer arrives.
- **When a result lands, put the figure (the PNG) and a few lines in front of
  the owner**; report markdown is for agents. If the work has an explainer
  (listed in `docs/STATUS.md` § Where things live), update it in place; never
  publish a second copy.

## Measurement traps

- **Seeds.** Run extra seeds when a registered reading depends on the spread.
  Do not run them to fill idle time once the seeds agree; the next question
  is the better use of the GPU.
- `run_body`'s memo is process-global: run one process per timed cell.
- Validate a search predicate by witness replay on v4, not v3 alone (v3 has
  no closures).
- Compare data arms at matched epochs when that gives them the same training
  budget. If corpus sizes differ, isolate the effect of the data with a control
  matched on training tokens, tokens per update and learning-rate schedule.
  Early stopping on validation CE confounds the comparison with training length.
- When a readout needs an open gate at baseline, check the gate is open there
  before registering a contrast on it. For a thresholded readout, use a
  same-seed replicate as the noise floor, or cite an existing one (a GPU rerun
  is not the same run).
- Until stack-machine-quotation-growth (#172) is fixed, cap any job that
  executes generated stack programs (policy rollouts, random walks, search):
  `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -- <command>`.
  A run killed by the cap is incomplete: never retry it uncapped or score its
  missing output as zero. Under py-spy the exit status says nothing either
  way (0 when the cap killed the run): check the unit's journal
  (`docs/GUIDE.md`, Long runs). The cap does not catch the
  second route: one action that squares an integer in a loop runs for hours on
  little fuel, and no deadline is checked inside an action. A search stuck on
  one task is likely that: read where it is stuck (same section), then leave
  the task out and record it as not run.
- The beam and the grader charge fuel differently: `stack_beam` gives every op a
  fresh `DEFAULT_FUEL_LIMIT`, while `stack_pbe.run_program` charges the whole
  program against one. A program the beam accepts can fail grading on fuel.
- Two tests have failed under CPU contention:
  `tests/test_generate_deep_corpus.py::test_resumed_serial_and_parallel_payloads_are_byte_identical`
  and `tests/test_compute_optimal_policy_size.py::test_aggregate_requires_full_matrix_and_selects_best_arms`.
  Rerun the failing one alone; if it fails alone, it is a real failure.

Whether the project is active, paused, or being worked in parallel with
something else is the owner's call and is not recorded here.
