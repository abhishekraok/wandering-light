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
| Stack-native waypoint oracle (cut a known stack program into pieces, hand the search the stack after each) | Prepared and registered on a branch, **not run**; review fixes in progress | branch `claude/stack-native-waypoints` |
| Shortest-fit selection (collect up to 8 fitting programs, pick the shortest) | Prepared and registered on a branch, **not run**; review in progress | branch `claude/shortest-fit` |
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

Both are on the training split only. Neither has been run beyond a 5-task
plumbing smoke. Both need a clean other-family review before their result can
land on `main`.

**Stack-native waypoint oracle.** Branch `claude/stack-native-waypoints`. The
registration (question, arms, predictions, what would change the plan) is the
last section of `hypotheses/oracle-waypoints.md` on that branch. Launch:
`checkpoints/stack-native-waypoints-20261213/launch/run.sh <checkout>`, 1 to
1.5 hours on 8 cores. Codex reviewed it at `c9d7c06`
(`codex-review-c9d7c06.md` in that run directory): one crash path on a
deadline and five medium findings about which tasks each arm counts. Do not
run it before those are fixed. The owner declined a run on December 13 and was
asked again the same morning once the CPU freed up; check for an answer before
starting.

**Shortest-fit selection.** Branch `claude/shortest-fit`. The registration is
appended to `hypotheses/learned-library-words.md` on that branch. Launch:
`checkpoints/learned-words-20261212/launch/shortest-fit.sh <checkout>`, about
30 to 45 minutes. Its built-in check: the `first` reading must reproduce the
frozen cells (85 and 95 of 291 for the learned words, 90 and 104 for the
authored macros). Why it is worth running: on the tuning slice 23% to 41% of
first fits fail the held-out examples, and failing authored fits are several
times longer than passing ones.

Review copies of both branches are checked out under
`~/repos/worktrees/wandering-light/`; they go stale when the branch moves.

## Waiting on the owner

- **Reading the locked test split.** Candidates: `BEST` (the policy-guided
  Python beam, 14.8% of dev), the Codex search with authored macros only
  (30.8%), and the frozen Codex system (59.0%, the best of 16 dev-scored
  configurations, so expect a lower test number). About 20 CPU-minutes. No
  explicit go has been given.
- **Running the waypoint oracle** (above).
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
