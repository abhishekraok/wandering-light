# Traced-synthesis handoff, 2026-12-13

Written by Claude on December 13, for the agent that continues this work and
for the owner. The owner's Claude plan ends that day, so nothing below should
need this session. Records are in [hypotheses/](../hypotheses/); this note
says what is running, what is prepared and what waits on the owner.

## State in one table

| Item | State | Where |
|---|---|---|
| Learned library words (the search mines words from its own solutions) | Result on `main`: +7 to 8 points on traced dev; against the 133 authored macros, inconclusive. Code on `main` since December 13 | [record](../hypotheses/learned-library-words.md), `experiments/learned_words/` |
| Pruning test (drop words the search does not use) | **Waiting to start by itself** when the machine is quiet | registration at the end of the same record |
| Stack-native waypoint oracle (cut a known stack program into pieces, hand the search the stack after each) | Prepared, registered and reviewed on a branch; **not run** | branch `claude/stack-native-waypoints` |
| Shortest-fit selection (collect up to 8 fitting programs, pick the shortest) | Prepared, registered and reviewed on a branch; **not run** | branch `claude/shortest-fit` |
| Codex native search (59.0% of traced dev) | Reviewed by Claude; stays off `main` by the owner's decision | [review](../reports/traced-stack-dsl-review-20261213/README.md) |
| Locked test split of `stack_pbe_traced_v1` | **Never read.** Needs the owner's explicit go | see "Waiting on the owner" |

## Running now: the pruning waiter

`checkpoints/learned-words-20261212/launch/prune-when-quiet.sh` was started at
10:02 am PT on December 13 (process id in `prune-when-quiet.pid` beside
`launch/`). It waits up to 36 hours for the one-minute load to stay under 9
for two minutes, then runs `launch/prune.sh` on 8 cores under the 12 GB cap,
from the checkout `~/repos/worktrees/wandering-light/learned-words`.

- **To read it:** the last `READING:` line of
  `checkpoints/learned-words-20261212/prune.log`. The registration says what
  each reading means ("little room", "helps", "hurts", "no effect").
  "incomplete" or "did not finish" is not a result: do not score it.
- **To record it:** add a result paragraph under the registration in
  [learned-library-words](../hypotheses/learned-library-words.md), with the
  dropped-word count from `prune-words.json` and, if step 2 ran, the four
  tuning-slice counts. Step 2's full rerun should give 85 and 95 of 291; say
  so if it does not.
- **If the waiter is gone and `prune.log` has no reading:** start it again with
  `checkpoints/learned-words-20261212/launch/prune-when-quiet.sh ~/repos/worktrees/wandering-light/learned-words`
  (detached, for example with `setsid nohup`). A rerun writes beside earlier
  files; it never overwrites them.
- Remove that checkout with `git worktree remove` once the result is recorded.

## Prepared, not run

Both use the training split only, and neither has been run beyond 5-task
plumbing smokes. Both passed Codex's high-effort review on December 13 after
several fix rounds (the `codex-review-*.md` files in each run directory). Each
has a checkout at the reviewed commit with a synced environment, and its tests
pass there. Each needs the owner's go-ahead and a quiet machine.

**Shortest-fit selection** (the cheaper one: about 30 to 45 minutes on 8
cores). Branch `claude/shortest-fit` at `6ef4dbd`; the registration is the
last section of `hypotheses/learned-library-words.md` on that branch.

    checkpoints/learned-words-20261212/launch/shortest-fit.sh ~/repos/worktrees/wandering-light/shortest-fit

- To read it: the `READING:` lines of `fits-read.log` in that run directory,
  one per registered rule and library. A `CAVEAT:` line means an input was not
  the registered cell. Rule 0 is the built-in check: the first-fit count must
  reproduce the frozen cells (85 and 95 of 291 for the learned words, 90 and
  104 for the authored macros).
- Why it is worth running: on the tuning slice 23% to 41% of first fits fail
  the held-out examples, and failing authored fits are several times longer
  than passing ones.

**Stack-native waypoint oracle** (1 to 1.5 hours on 8 cores). Branch
`claude/stack-native-waypoints` at `2b88b01`; the registration (question,
arms, predictions, what would change the plan) is the last section of
`hypotheses/oracle-waypoints.md` on that branch.

    checkpoints/stack-native-waypoints-20261213/launch/run.sh ~/repos/worktrees/wandering-light/stack-native-waypoints

- To read it: `result.json` in that run directory against the registration's
  "What would change the plan". An arm with ungraded tasks reports them; do
  not count them as misses.
- The owner declined a run on December 13 and was asked again the same
  morning; check for an answer before starting.

**Landing them.** A result is written under its registration on the branch,
and the branch lands on `main` with it. The two branches both change
`beam.cpp` and `beam.py` and conflict with each other, so whichever lands
second needs a merge, both sets of pinned-search tests rerun, and a review of
the merged engine.

## Waiting on the owner

- **Reading the locked test split.** Candidates: `BEST` (the policy-guided
  Python beam, 14.8% of dev), the Codex search with authored macros only
  (30.8%), and the frozen Codex system (59.0%, the best of 16 dev-scored
  configurations, so expect a lower test number). About 20 CPU-minutes. No
  explicit go has been given.
- **Running shortest-fit selection and the waypoint oracle** (above).
- **Landing any part of the Codex campaign branch** `codex/traced-stack-dsl`
  (about 19,900 lines, local to `~/.codex/worktrees/traced-stack-dsl/`, not
  pushed). The review lists seven things to fix first and the smallest pieces
  that could land alone.
- **Whether other-family review is still required** for landing on `main`
  when no Claude session is available. `CLAUDE.md` requires it today.
- program-embeddings-mutual-execution (#193), the pull request that trains
  program embeddings with mutual execution supervision: Claude's review of
  December 13 asks for fixes; they belong to its Codex author.

## Not started, in rough order of value

1. A guide on the fast engine: the learned-words beam has no policy. The
   paused branch `codex/traced-policy-paired` is the nearest code.
2. Control flow in the mining corpus: the 28-op search never produces
   `ifte`, `filter` or a comparison, so the mining rule never sees them
   (47 of the 51 tasks only the authored macros solve need one).
3. Training on all 1,911 witnesses, the registered next step of
   [traced-expert-witness-training](../hypotheses/traced-expert-witness-training.md).
   The 1,337-witness run took 18 minutes of GPU and 35 minutes of three CPU
   processes for the dev read.
4. Deducing loop-body examples from the outer examples, as in the λ² system.

The prior-work report these come from is on UltraDesk at
`~/personal-data/reports/synthesis-subgoals-and-libraries-2026-12/README.md`.

## Rules that still apply

No reads of the test split without the owner's go. Tune on the training
tuning slice, never on dev. Cap every job that executes generated stack
programs (`CLAUDE.md`, Measurement traps). The Codex campaign branch stays
off `main`.

## A prompt for the next agent

> Read `goals/traced-handoff-20261213.md` in wandering-light. First check
> whether the pruning test has a `READING:` line in
> `checkpoints/learned-words-20261212/prune.log` and record it as that note
> describes. Then report the state of the two prepared branches and what
> still waits on me. Start no search over an hour and no test-split read
> without asking.
