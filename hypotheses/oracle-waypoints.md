# If the solver is handed the reference trace's intermediate values, how many long traced tasks become solvable?

**Registered December 12, before the measured runs.** The owner's idea is hierarchical search: a long task is a chain of short ones when the solver knows the intermediate values to aim for. Before anyone builds a model that predicts those values, this measures the ceiling with the true values from the reference trace. Training split of `stack_pbe_traced_v1` only; dev and test are not opened.

## Registration

**Tasks.** The 825 training tasks in bands 4–5 (596), 6–8 (220) and 9+ (9) of the 2,344-task split (`payloads-test-carve/stack_pbe_traced_v1_train.jsonl.gz`, sha256 `f605bfc0…`). The 9+ band has only 9 training tasks, so its rate moves in steps of 11 points.

**Waypoints.** A waypoint for a target is another traced value of the same reference solution with fewer Python steps. It is read from the graded trace files (`traced-values-20261207/graded-*.jsonl`) on the target's own 6 shown and held-out inputs. It must be recorded on every one of them, be one value per input, and differ from the target's values. These files hold every traced value with a closed expression over the arguments, so they include more than the sibling tasks in the payload. Values without a closed expression (a loop counter mid-loop, a dict) were dropped by the tracer and are not available without re-tracing; they are out of scope here. An **ancestor** is a waypoint whose expression is an AST subtree of the target's inlined expression, so a true dataflow intermediate. Counts before any search:

| band | tasks | with a waypoint | with an ancestor |
|---|---:|---:|---:|
| 4–5 | 596 | 428 | 412 |
| 6–8 | 220 | 174 | 169 |
| 9+ | 9 | 9 | 9 |

Of the 1,595 waypoint values, 438 have the same expression as some dev task and 5 as a world-v3 eval task. They are values that training solutions compute on training inputs, and nothing is trained, so they are kept and counted.

**Solver.** Primary: the single no-model routine `author0` from the traced-native-stack-search branch, a beam over the 28 mark instructions plus 133 fixed authoring words (from the repository's macro library at `85253cf`, which predates the traced data). Settings: depth 4 words, width 360, 30,000 states, 140,000 attempts, 3 probes, fuel 2,048. The budget is counted in search work, not seconds, so the arms do not depend on machine load. It is run as a black box from `~/.codex/worktrees/traced-stack-dsl/wandering-light` (HEAD `343b4cc`, code identical to `0302e3a`), `python -m wandering_light.traced_stack_solve --arms authoring …`. Secondary, if time allows: the full frozen system at the same commit. Its priors, decoders and selector were fitted on solved programs from this training split, so its direct rate here is inflated; it is reported as a separate line and not used for the reading.

**Arms** (every search at the same budget):
1. **direct:** inputs → target.
2. **midpoint:** inputs → w, then inputs + w → target. w is the ancestor (or, with no ancestor, the waypoint) whose step count is nearest half the target's.
3. **best:** the same two searches for every waypoint; solved if any one composes and passes.
4. **chain:** every ancestor (else every waypoint) in step order; stage k searches inputs + w1…w(k−1) → wk, the last stage inputs + all waypoints → target.

**Composition and grading.** The stage programs compose into one mark-28 program `COPY(n) P1 COPY(n+1) P2 … P_last`, where `COPY(n)` duplicates the top n stack items (`dup`, `over over`, or `quote (swap cons)^(n−1) dup [ i ] dip i`). A program that ran on a stack runs the same with more items beneath, since no op reads the stack depth. The composed program runs on the original inputs and is graded by the unmodified `stack_pbe_eval.grade` on shown and held-out examples, with `run_body.cache_clear()` before each. Every stage tuple composes mechanically, so "stages found, not composed" should be empty; stages that each fit their shown examples but whose composition fails held-out are reported as their own outcome.

**Controls.** (a) direct rerun once at the same settings: the search is deterministic, so the two runs should agree exactly, and that is the noise floor. (b) **direct-big**, a compute control: depth 8 words, width 720, 120,000 states, 560,000 attempts (four times the work of one search, about what a three-stage chain spends). If chain gains disappear against direct-big, the gain is search budget, not the waypoints.

**Pilot (disclosed).** The pipeline was tested on the 430 band-3 tasks, which are not in the measured set: direct 159 (37%), midpoint 161, best single 190, chain 212 (49%), with 346 of 430 having a waypoint. Composed programs graded by my scorer agreed with the solver's own grade on all 430 direct rows.

**Prediction.** Per band, composed and graded:

| band | direct | midpoint | best single | chain |
|---|---:|---:|---:|---:|
| 4–5 | 25% | 28% | 35% | 38% |
| 6–8 | 12% | 15% | 22% | 28% |
| 9+ | 0–1 of 9 | 1 | 2 | 2–3 of 9 |

Among chain failures, I expect a waypoint stage (inputs → a Python intermediate) to fail more often than the final stage, because Python values such as `len(a0) // 2 - 1` or a sliced list are several stack words each.

**Reading.** In the 9+ band:
- chain composes and passes on **at least 5 of 9**: a waypoint predictor is worth building;
- **2 or fewer of 9**: it is not, because even true values leave the long tasks out of reach of a short search;
- 3–4 of 9: decided by band 6–8. Chain at least 20 points above direct and at least twice direct, and still at least 10 points above direct-big: worth building. Chain under 10 points above direct, or not above direct-big: not worth building.

**What would change my mind.** If chain is within 5 points of direct in 6–8, Python intermediate values are not useful stack subgoals and the hierarchy idea needs a different notion of waypoint. If chain is at least 60% in 6–8, the decomposition is far stronger than I expect and the predictor is the bottleneck.

## Code and evidence

Driver: [oracle_waypoints.py](../experiments/traced_values/oracle_waypoints.py). Run output: `checkpoints/oracle-waypoints-20261212/` in the main checkout.
