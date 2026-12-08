# Can programs sampled from the policy reach the reward that expert iteration's beam finds?

**Draft, not registered: waiting for the owner's review. Nothing has run.**

## Question

Expert iteration (EI: search for programs, keep the ones that pass held-out examples, train on them) is already a form of RL. It applies a 0/1 reward as a filter and does behaviour cloning on what passes ([traced-search-then-train](traced-search-then-train.md)).

Hold BEST fixed and give each task the same search budget. Do programs **sampled from the policy** (how policy-gradient RL collects data) reach that reward on as many traced training tasks as **BEST's beam** (how EI collects them)?

Only the collector changes.

## Why

The owner asked whether EI is "slow RL" and whether to "just do RL". The two methods differ in a few ways.

- **EI's update** is cross-entropy on verified programs. That would be REINFORCE with a 0/1 reward and no baseline, except that the programs come from a deduplicated beam, not from the policy π. So it is maximum-marginal-likelihood training, not an unbiased policy gradient.
- **Policy-gradient variants** (REINFORCE, RLOO, GRPO, using failures as negatives) learn only from what samples from π actually reach.
- **Beam 64** finds a passing program for 16.6% of training tasks.

If sampling reaches the reward much less often, plain RL starts with far less signal than EI, and the answer is no. If it reaches it as often, a full RL arm is worth building.

The gate costs about 2 CPU hours. It trains nothing and reads no dev tasks.

## Design

- **Tasks (Q):** final-carve training tasks with `sha256(behaviour) % 4 == 0`, about 717 of 2,867. The rule is fixed now. Q has no reference programs, and nothing from dev is used.
- **Policy:** BEST (`staged-s0-e3@e5a0b139`), held fixed, on CPU. Each cell runs as one process.
- **Beam arm (B):** `solve.solve_tasks` with `replace(BEST, library=False)`: beam 64 × depth 48, guard both, state cap 16,384.
- **Sample arm (S):** `experiments/certified_coverage/rollout.walk`, the legal-masked sampler from certified-coverage (#170), called once per task.
  - 64 walkers start from the shown inputs with the shown outputs as the target. They sample at temperature 1, at most 48 ops each, with the same 16,384-atom cap. There is no visited set: draws are with replacement.
  - The seed is derived from `(s, sha256(behaviour))`, so the draws do not depend on task order or on a resume.
- **Matched spend:** a walker step runs all 28 ops on every shown example (`_successors`), as one beam node expansion does. Each task's budget is 2,960 expansions, round one's median spend on training tasks the beam did not solve (2,958 over 2,531 rows). If all 64 walkers stop without a fit before the budget is spent, another 64 run on the next seed index.
- **Reward:**
  - A program scores 1 if it passes the task's held-out examples. It is graded with `grade(..., empty_is_identity=True)`, as `solve` grades.
  - Each task commits to one program, without looking at held-out examples, as EI does: the fit of the lowest-numbered walker in the first batch that has a fit.
  - Rewards are also counted per walker.
- **Library off in both arms,** so neither arm's earlier finds help it on later tasks.
- **Differences left in and disclosed:**
  - The sampler has no quotation guard. Plain RL would not have one either.
  - The sampler checks for a fit only on the op it draws, while the beam checks every legal successor. A free second count, **S_look**, records whether any legal successor of a visited state fits and passes held-out. It needs no extra search executions and is an upper bound on sampling plus a one-step check.

## Comparison and seeds

- **Beam:** run once, since it is deterministic. As a drift check, report any task in Q, outside round one's library fits, whose row differs from round one's (`round1/train-solve*.json`, joined by behaviour).
- **Sampler:** seeds 0 and 1. The gate's noise floor is R_g = |S0 − S1| in tasks.
- **Matched:** policy, tasks, depth, state cap, cost of one expansion, per-task budget, held-out grading and the one-program commit.
- **Reported, not forced equal:** executions and expansions per arm.

## Readout and registered rule

`sample_gate.py report` gives these by band (0–1 / 2 / 3 / 4–5 / 6–8 / 9+) and in total, as counts and as a percentage of Q:

- B, S0, S1 and S_look;
- the overlaps |S∖B| and |B∖S|;
- median program length;
- executions;
- **k**, the number of the first batch's 64 walkers that pass held-out.

The share of Q with 0 < k < 64 is the share of tasks where a sampled GRPO group would have any reward variance to learn from. Compare it with the 69% of the LLM proposer's GRPO groups that had none ([proposer-diversity-collapse](proposer-diversity-collapse.md)).

The bar is max(R_g, 6) tasks, in the style of round one's max(R, 6).

- **Closed** (the beam is what makes the reward reachable): in both seeds, S < 0.4·B, B − S ≥ max(R_g, 6) and |S∖B| < 0.3·B.
- **Open** (sampling reaches the reward): in both seeds, S ≥ 0.8·B or |S∖B| ≥ 0.3·B.
- **Anything else:** report it. That alone does not start stage 2.

## Prediction

- **B:** 82 to 119 tasks (11–17% of Q). Round one found 476, 150 of them library fits; scaled to a quarter, that is 119 found, 82 without the library fits. With the library off, search may find some of those 150 itself.
- **S:** about 0.3·B (range 0.1–0.6·B), mostly in bands 0–1 and 2, with |S∖B| ≤ 0.1·B.
- **k:** 0 on at least 90% of Q. At most 5% of Q has 0 < k < 64.
- **S_look:** about 0.5·B.
- **The gate closes.** Priors:
  - randomized-beam-retention (#183): Gumbel noise in the beam scored 7/24 against 8/24.
  - novelty-reduction (#171): self-set goals solved 6 and 9 of 258 world-v3 dev tasks, against the recipe's 11.
  - LLM proposer GRPO: 69% of groups had no reward variance.

**What would change our mind:**

- **Closed:** the answer to the owner is "not plain policy-gradient RL from BEST". The beam turns a sparse reward into usable labels, so EI is already the right RL here. One limit: BEST is held fixed. An RL loop sharpens its own policy, so this shows RL would *start* with much less signal, not that it could never catch up.
- **S ≥ 0.8·B:** sampling reaches the reward. Register stage 2:
  - a sampled harvest over all 2,867 training tasks with the library on;
  - retrained from scratch with EI's recipe (`staged_new_fixed --new-tasks`);
  - three seeds paired with EI's treatment seeds on traced dev, under round one's rule;
  - then RLOO against filtered behaviour cloning on the same samples.
- **|S∖B| ≥ 0.3·B:** sampling finds *different* tasks. The next step is EI round two with a collector that uses both beam and samples, not RL.
- **S_look ≥ 2·S:** the beam's one-step fit check, not its ranking, is doing much of the work. Report this with the verdict.

## Cost

- **CPU:** about 2 h at round one's 3.1 s per task: the beam about 37 min, each sampler seed about 37 min.
- **GPU and dev reads:** none.
- **Limits:** every cell runs under the 12 GB `systemd-run` scope.

## Code to write

- **`experiments/traced_search_train/sample_gate.py`, about 90 lines:**
  - builds Q;
  - runs a beam cell through `solve.solve_tasks`;
  - runs a sample cell that loops `rollout.walk` per task with the budget and top-up rule, grades with `grade`, and appends one row per task (commit, dirty flag, tasks sha256, seed), skipping finished tasks on resume;
  - `report`: counts, overlaps, the k histogram, and one PNG by band.
- **`experiments/certified_coverage/rollout.py`, about 8 lines:** a `lookahead=False` keyword that records the first legal successor equal to the target. The default leaves #170's behaviour unchanged.
- **`tests/test_sample_gate.py`, about 30 lines:** the same seed gives the same walks; top-up stops at the budget; `report` on toy rows.
- **Reused unchanged:** `rollout.walk`, `Procedure`, `PolicyScorer`, `solve_tasks`, `BEST`, and round one's rows.
- **Output:** `checkpoints/traced-search-train-20261207/rl-gate/` in the main checkout.

## Risks

1. **Hangs and blow-ups.** Without the guard, walkers reach `dup cat` doubling and big-integer ops more often than the beam (stack-machine-quotation-growth, #172). Mitigations:
   - the 12 GB cap and a pid-file watchdog;
   - rows written per task;
   - a task that hangs is recorded as not run in *both* arms. It is never retried uncapped and never scored as zero.
2. **Fixed policy.** The gate measures where RL starts, not where it ends up.
3. **Spend mismatch.** Walkers that die early spend less. The top-up rule spends the budget. If the sampler's total executions are below 0.8× the beam's, the verdict carries that caveat.
4. **One temperature.** Temperature stays at 1, because that is what on-policy means. A result near a threshold carries temperature as a caveat, not as an extra cell.
5. **Thresholds.** 0.4 and 0.8 are judgment calls, fixed here before running.

## Smallest version

This gate is the smallest version: Q, one beam pass, two sampler seeds, about 2 CPU hours and about 130 lines including tests. Nothing trains and nothing reads dev. Stage 2 is drafted only if the gate opens.

## Alternatives considered

A design panel weighed these (three designers, three judges; all three judges picked this gate).

- **Online beam updates** (beam collector, 12 fine-tunes during the training pass, with a batch fine-tune control on the same step schedule). It isolates EI's "slow" update schedule cleanly, but predicts a null inside the bar and never tests sampling. It is the follow-up if the gate closes and the update schedule is still in question.
- **Online policy gradient with verified negatives.** It changes three or four things at once, about 40 negative pairs are expected, and its rows and starting point are not matched to EI.
- **A sampler inside `solve.py` (`search="sample"`).** It matches the beam more tightly but adds about 120 lines to a core entry point. `walk` answers the gate first.
- **Sampled GRPO or RLOO now.** Both depend on the precondition this gate measures.
- **A value head or per-step credit.** The distance regressor in [typed-policy-and-value-probes](typed-policy-and-value-probes.md) did not improve move ordering.
