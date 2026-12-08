# Would plain RL from BEST get enough reward signal on the traced training tasks?

**Draft, not registered: waiting for the owner's review. Nothing has run.**

## Question

Policy-gradient RL (REINFORCE, RLOO, GRPO) samples groups of programs from the policy and learns from the reward differences within each group.

Start from BEST and sample a group of 64 programs per training task. On how many tasks does a group contain any program that passes the held-out examples? On how many is it **mixed**, with some programs passing and some failing, so that a group baseline yields a gradient? Compare those counts with the labels that expert iteration's beam already yields on the same tasks.

## Why

The owner asked whether expert iteration (EI) is "slow RL" and whether to "just do RL". EI here is search-based policy improvement followed by supervised imitation of the verified programs, i.e. filtered behaviour cloning ([traced-search-then-train](traced-search-then-train.md)). It shares RL's verifier reward but not RL's sampler: its labels come from the beam, not from the policy's own samples.

Plain RL learns only from what its samples reach. If groups sampled from BEST are almost never mixed, a GRPO or RLOO run starts with far less signal than the labels EI gets from the beam. This gate measures that before anything trains. It costs 1–2 CPU hours, trains nothing and reads no dev tasks.

## Design

- **Tasks (Q):** final-carve training tasks (pinned payload `d70135b3…`) with `int.from_bytes(sha256(behaviour).digest(), "big") % 4 == 0`: **735** of 2,867. The gate uses only this file and round one's training rows. Traced dev and world-v3 dev results play no part in setting or applying the rule.
- **Sampler:** the existing `experiments/certified_coverage/rollout.walk`, unchanged in behaviour.
  - Scorer: `PolicyScorer` on BEST (`staged-s0-e3@e5a0b139`), CPU.
  - Settings: `Procedure(n=64, budget=48, temperature=1.0, max_state_atoms=16_384)`.
  - Each walker starts from the shown inputs with the shown outputs as its target and samples one legal op at a time from BEST's legal-masked distribution. Legal means the machine does not refuse it, as in certified-coverage (#170); there is no quotation guard.
  - A walker stops on fitting the shown examples, when no op is legal, past the atom cap, or after 48 ops.
- **Groups:** two per task, from seeds 0 and 1, of 64 walkers each. There are no top-ups and no lookahead.
- **Reward per walker:** 1 if the walker fits the shown examples and `grade(ops, task, empty_is_identity=True).solved` holds, which means it passes the shown and held-out examples under the grader's whole-program fuel. Every walker that fits is graded. **k** is the number of rewarded walkers in a group (0–64).
- **Beam reference (no new beam pass):** round one's rows on Q (`round1/train-solve*.json`, beam 64 × depth 48, library on):
  - **Y = 86** tasks (11.7% of Q) were verified from search;
  - 131 (17.8%) counting library fits.
- **Spend:** reported per group, not matched:
  - walker steps (each runs all 28 ops on every shown example, as one beam expansion does);
  - executions, from a tally that `walk` gains;
  - wall time.

  These sit beside round one's beam expansions and executions on the same tasks.

## Readout and registered rule

For each seed, by band (0–1 / 2 / 3 / 4–5 / 6–8 / 9+) and in total, as counts and as a percentage of Q:

- **p**, the per-walker positive rate;
- **A**, tasks with k ≥ 1: what REINFORCE, or behaviour cloning on samples, could learn from;
- **M**, tasks with 0 < k < 64: groups with a nonzero GRPO/RLOO advantage;
- the overlap of A with the beam's 86;
- spend.

**Rule.** M is compared with Y because one RL pass over Q gets gradient from M tasks, at roughly one beam search's cost per group, while EI gets labels from Y.

- **Not enough signal:** in both seeds, M < 0.4·Y = 34 tasks (4.6% of Q). At M = 34, a 256-group update batch would hold about 12 groups with any gradient.
- **Enough for a pilot:** in both seeds, M ≥ 0.8·Y = 69 tasks (9.4% of Q).
- **Inconclusive:** anything else, including the two seeds landing on different sides.
- **Missing tasks:** a task that hangs or is killed by the cap is recorded as not run, never scored as zero.
  - "Not enough signal" stands only if it still holds with every missing task counted as mixed.
  - "Enough for a pilot" stands only if it still holds with every missing task counted as k = 0.

## Prediction

- **p:** under 1% of walkers.
- **A:** about 25 tasks (3.4% of Q), mostly in bands 0–1 and 2.
- **M:** about 20 tasks (2.7% of Q).
- **Verdict:** not enough signal.
- **Priors:**
  - randomized-beam-retention (#183): Gumbel noise in the beam scored 7/24 against 8/24;
  - novelty-reduction (#171): self-set goals solved 6 and 9 of 258 world-v3 dev tasks, against the recipe's 11;
  - LLM proposer GRPO: 69% of groups had no reward variance ([proposer-diversity-collapse](proposer-diversity-collapse.md)). That was a different policy and task, so it is context only.

**What would change our mind:**

- **Not enough signal:** the answer to the owner is "not plain policy-gradient RL from BEST now". The beam is what turns the sparse reward into labels, and EI uses it. Two limits:
  - BEST is held fixed. An RL loop sharpens its own policy, so this measures where RL would start, not where it could end up.
  - A better starting point may change the answer. The cheap next cell reruns the gate from EI's best treatment seed: EI first and RL as a finisher is the usual recipe.
- **Enough for a pilot:** register a small online RL pilot separately. It would be RLOO from BEST on training tasks only, with fresh groups after each update, against EI round two at matched search spend.
- **Inconclusive:** report it. No stage 2.

## Cost

- **CPU:** 1–2 h, a rough estimate. Two groups per task cost roughly two beam passes over Q, and round one's beam ran at 3.1 s per task with the library on.
- **GPU and dev reads:** none.
- **Limits:** every run under the 12 GB `systemd-run` scope.

## Code to write

- **`experiments/traced_search_train/sample_gate.py`, about 60 lines:**
  - builds Q;
  - runs `walk` per task for a seed, grades every walker that fits, and appends one row per task: k, ops of the rewarded walkers, steps, executions, seconds, and commit, dirty flag, tasks sha256 and seed. It skips finished tasks on resume;
  - `report` prints the table and one PNG by band.
- **`experiments/certified_coverage/rollout.py`, about 5 lines:** an executions tally on `Walk`. Walks and hits are unchanged.
- **`tests/test_sample_gate.py`, about 20 lines:** the same seed gives the same rows; `report` on toy rows.
- **Output:** `checkpoints/traced-search-train-20261207/rl-gate/` in the main checkout.

## Risks

1. **Hangs and blow-ups.** Unguarded walkers reach `dup cat` doubling and big-integer ops more often than the beam (stack-machine-quotation-growth, #172), and `walk` has no deadline. Mitigations:
   - the 12 GB cap;
   - rows written per task;
   - a pid-file watchdog;
   - the missing-task rule above.
2. **Fixed policy.** See the first limit under "Not enough signal".
3. **Fuel.** Walkers, like the beam, give each op fresh fuel, but the grader charges the whole program. A fit that fails grading on fuel scores 0, as it would for EI.
4. **One temperature.** Temperature stays at 1, because that is what on-policy means. A result near a threshold carries temperature as a caveat, not as an extra cell.
5. **Thresholds.** 0.4·Y and 0.8·Y are judgment calls, fixed here before running.

## Smallest version

This gate is the smallest version: two groups of 64 walkers per task on 735 training tasks, with the beam taken from rows that already exist. It is about 85 lines with the test. Nothing trains and nothing reads dev.

## Alternatives considered

A design panel weighed the first four (three designers, three judges). A Codex review then cut the panel's pick down to this gate.

- **Beam against sampler at matched spend, with a top-up rule and a lookahead count** (the first draft). It measured how many labels each collector harvests, not the gradient signal RL needs. Its beam pass repeated round one's rows, its spend matching was not real, and the lookahead count was an oracle over held-out examples.
- **Online beam updates** (beam collector, 12 fine-tunes during the training pass, with a batch fine-tune control). It isolates EI's update schedule but predicts a null inside the bar and never tests sampling. It is a follow-up if the update schedule is still in question.
- **Online policy gradient with verified negatives.** It changes three or four things at once, with about 40 negative pairs expected.
- **Sampled GRPO or RLOO now.** Either depends on the signal this gate measures.
- **A value head or per-step credit.** The distance regressor in [typed-policy-and-value-probes](typed-policy-and-value-probes.md) did not improve move ordering.
