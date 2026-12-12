# If the solver is handed the reference trace's intermediate values, how many long traced tasks become solvable?

**Not worth building a waypoint predictor on these waypoints (December 12), as the registered 9+ reading says.** Handed every true intermediate value the trace recorded, the author0 search solves **0 of 9** 9+ tasks with the full chain (1 of 9 with the best single waypoint), against 0 of 9 directly. In 6–8 the chain solves **30 of 220 (13.6%) against 20 (9.1%)** directly, +4.5 points, well short of the predicted 28%. In 4–5 the gain is real: 205 against 142 of 596 (34% against 24%). Four times the search work without waypoints gains 0 in 6–8 and 6 in 4–5, so the 4–5 gain comes from the waypoints, not from extra search. The dominant obstacle is coverage, not stack-unnaturalness: the trace records a value only where it has a closed expression, so the last waypoint is still several Python operations short of the target (in 6–8, a median of 5 steps when the final stage fails against 2 when it succeeds), and 84 of the 85 failed final stages in 6–8 and 9+ are more than one operation away from what was handed over. 46 of 220 tasks in 6–8 have no waypoint at all. Waypoints from closed traced values are too coarse; a predictor would need values inside loops and comprehensions, which the tracer drops. The full frozen system (secondary, its learned parts fitted on this split) gets closer but also stays under the bars: chain 2 of 9 in 9+ and 79 against 60 of 220 in 6–8, with stages that fit their 6 shown examples but compose into programs that fail held-out as common as missing stages.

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

## Result, author0 (December 12)

Registration committed at `cdedf17`; all four author0 jobs ran after it, one at a time on CPUs 8–15 under the 12 GB cap. Wall clock: direct 121 s, 3,827 stage tasks 392 s, direct-big 228 s. Counts are composed programs that pass the unmodified grader on shown and held-out examples.

| band | tasks | with a waypoint | direct | midpoint | best single | chain | direct-big (4× work) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4–5 | 596 | 428 | 142 (23.8%) | 146 (24.5%) | 188 (31.5%) | **205 (34.4%)** | 148 (24.8%) |
| 6–8 | 220 | 174 | 20 (9.1%) | 19 (8.6%) | 29 (13.2%) | **30 (13.6%)** | 20 (9.1%) |
| 9+ | 9 | 9 | 0 | 0 | 1 | **0** | 0 |

![Solve rate by band and arm](../checkpoints/oracle-waypoints-20261212/figure.png)

- **Noise floor.** The direct rerun returned the same program on all 825 tasks: the search is deterministic at a work budget, so any difference between arms is the arm.
- **Paired.** In 6–8, chain solves 22 tasks direct misses and misses 12 that direct solves (two-sided sign test p = 0.12). In 4–5 it is 128 against 65 (p < 10⁻⁵). Direct, best single and chain together solve 49 of 220 in 6–8 (22%) and 286 of 596 in 4–5 (48%).
- **Stages found, not composed: none.** Every stage tuple composes mechanically with `COPY(n)`. Composed programs that fit every shown example and fail held-out are counted as failures: 22 for chain in 6–8, 60 in 4–5 (direct: 15 and 60).
- **Midpoint is no better than direct.** The waypoint nearest half the steps is often an early, cheap value (`len(a0)`, `a0 + 1`), which leaves most of the work in the second stage.

**What stops the chain, in 6–8 and 9+** (183 tasks with a waypoint, 30 solved; from `scores.json` and `obstacles.json`):

| obstacle | tasks |
|---|---:|
| no waypoint at all (6–8) | 46 of 220 |
| final stage not found, every waypoint stage found | 71 |
| a waypoint stage not found (with or without the final stage) | 59 |
| all stages found, composition fails held-out | 23 |

- **Coverage dominates.** Of the 85 final stages not found, 84 are more than one Python operation beyond the values handed over: the trace has a waypoint only where a value has a closed expression, so the body of a comprehension, a loop accumulator or a final combination of several values is not one. In 6–8 the remaining gap is a median of 5 steps for failed final stages against 2 for found ones. Example: `sum(((2 * i - 1) ** 3 for i in range(1, a0 + 1)))` (7 steps) has the single waypoint `a0 + 1`.
- **Unnatural intermediates are second.** 73 waypoint stages were not found; 18 of them are one Python operation from values already on the stack. These are `set` order (`list(set(...))`), tuples sorted by key, and routing in a stack that grows with each waypoint: with `a0, a1, a0 + a1, a0 - a1, abs(a0 - a1), a0 + a1 - abs(a0 - a1)` on the stack, `a0 + a1 + abs(a0 - a1)` is one `add` of two buried values, which a depth-4 search did not route. The other 55 are several operations away, mostly multi-step first waypoints such as `[num for num in a0 if num % a1 != 0]`.
- **The waypoint alone is not the state.** For 331 of 456 single waypoints in 6–8 (73%) the target is not even a function of the waypoint on the task's 18 inputs, so keeping the inputs is necessary; the composition does keep them, so this did not limit the arms here, but any predictor-driven scheme must too.

**Three that became solvable** (direct failed, chain composed and passed):
- `sum([x ** 2 for x in a0 if x % 2 == 0])` (6 steps), waypoint the filtered squares list: `dup [ 1 1 add over over div mul sub 0 eq? ] filter [ dup mul ] map 0 [ add ] fold swap drop`.
- `len([i[1] for i in list(enumerate(a0))]) - 1` (6), from the length waypoint: `over over drop 0 [ drop 1 add ] fold 1 sub swap drop swap drop`.
- `(len(a0) + 1) * (len(a0) + 2) // 2 - sum(a0)` (7), from `len(a0)`, `sum(a0)`, `len(a0) + 1`, `len(a0) + 2`, each a short stage.

**Three that did not:**
- `sum(((2 * i - 1) ** 3 for i in range(1, a0 + 1)))` (7): only waypoint `a0 + 1`; the loop body has no waypoint.
- `list(set([num for num in a0 if num % a1 != 0]))` (6): neither the filter nor the `set` order was found.
- `max((sum(a0[i:i + a1]) for i in range(len(a0) - a1 + 1)))` (9+): waypoints `len(a0)` and `len(a0) - a1 + 1` found, the sliding-window maximum was not.

**Reading against the registration.** 9+ chain 0 of 9, at most 2: not worth building a predictor of these waypoints. The 6–8 tie-breaker agrees: chain is 4.5 points above direct and direct-big, under the 10-point bar. The prediction was right about direction and wrong about size in 6–8 and 9+ (predicted 28% and 2–3 of 9). It was wrong about which stage fails: final stages fail more often than waypoint stages, because the waypoints stop short.

## Secondary line: the full frozen system (December 12)

The same payloads through the full frozen native system at `343b4cc` (`traced_frozen_entry _scoped_native`, CPUs 8–15, 12 GB cap): direct 2,590 s, stages 3,510 s. Its priors, decoders and selector were fitted on solved programs from this training split, including witnesses for many of these very targets but not for the stage tasks, whose inputs carry extra values. So its direct rate is inflated relative to the waypoint arms, and this line does not enter the reading. Search budgets are counted in work here too, with no per-task time limit.

| band | tasks | direct | midpoint | best single | chain |
|---|---:|---:|---:|---:|---:|
| 4–5 | 596 | 327 (54.9%) | 286 (48.0%) | 317 (53.2%) | 307 (51.5%) |
| 6–8 | 220 | 60 (27.3%) | 71 (32.3%) | 79 (35.9%) | **79 (35.9%)** |
| 9+ | 9 | 0 | 1 | 2 | **2** |

![Solve rate by band and arm, full frozen system](../checkpoints/oracle-waypoints-20261212/frozen-figure.png)

- **6–8:** chain gains 32 and loses 13 against direct (sign test p = 0.007), +8.6 points. **9+:** 2 of 9 with chain or best single, 0 directly. Both stay under the registered bars (at most 2 of 9; under 10 points in 6–8), though closer than author0.
- **4–5 goes down** with waypoints, 307 against 327. The direct row has the in-split training advantage the stage tasks lack, so this does not show that waypoints hurt.
- **Overfit stages become as common as missing ones.** Of the 6–8 chains, 46 have every stage fit its shown examples and the composition fail held-out, against 49 with a stage not found; in 9+ it is 5 of 9. Each stage is fitted on 6 examples, and errors compound across stages. Missing stages again split towards coverage: 32 final stages several operations beyond the last waypoint, against 20 waypoint stages (1 of them one operation away).

**Limits.**
- Waypoints are closed traced values only. Values without a closed expression (loop state, comprehension elements, dicts) were not re-traced; a finer-grained trace could change the coverage reading, and that is the obvious next measurement if the idea is pursued.
- author0 searches at most four authoring words per stage. The stronger frozen system raises every arm and the 6–8 gain (+8.6 points), but not past the bars; its learned parts make its own comparison unfair to the waypoint arms.
- The chain hands every earlier waypoint to every stage. That makes the stack grow, which costs routing; a chain that passes only the inputs and the newest few waypoints is untested.
- The 9+ band has 9 tasks; the reading there is the registered one but rests on very few tasks.
- 438 of the 1,595 waypoint values have the expression of a dev task and 5 of a world-v3 eval task; they are training-solution values on training inputs and were kept.
- Multi-stage arms spend more search than direct (one search per stage); direct-big is the compute control.

## Code and evidence

Driver: [oracle_waypoints.py](../experiments/traced_values/oracle_waypoints.py) (`build`, then `score`). Solver: `~/.codex/worktrees/traced-stack-dsl/wandering-light` at `343b4cc` (clean), invoked by `solve.sh`, `run-author0.sh` and `run-frozen.sh` in the run directory. Run output, all in `checkpoints/oracle-waypoints-20261212/` in the main checkout: `plan.json` (targets, waypoints, stage ids), `direct.jsonl.gz` and `stages.jsonl.gz` (payloads, sha256 `30e715d4…` and `009757a2…`), the solver's `direct.json`, `direct-repeat.json`, `direct-big.json`, `stages.json` with their `.rows.jsonl` and `.time`, `scores.json` (per-task outcomes and composed programs), `obstacles.json` (`obstacles` subcommand), `score.log` (each program logged before grading) and `figure.png`; the frozen line's files carry a `frozen-` prefix. Scores were regenerated from the clean commit `28954fb`; `obstacles.json` from the commit that adds this line.

## Follow-up: loop-body waypoints (registered December 12, before the measured runs)

The first run's failures were coverage: loop bodies and comprehension elements had no waypoint. The owner approved a follow-up with two jobs: the ceiling when the solver is also told what each loop body does, and a census of the shapes a long task decomposes into.

**Re-tracing.** Every traced task is a closed expression over the arguments, so its only loops are comprehensions, generator expressions and higher-order builtins. A statement loop's values never close, so they never became tasks. Evaluating the target's own expression with each comprehension instrumented therefore records every iteration's element, predicate result and the values the body reads from outside, without running the downloaded solution. The expression must pass an AST whitelist (no dunder names or private attributes, whitelisted builtins only), run under a 2-second alarm, and reproduce the target's outputs.

**What becomes a sub-task.** A comprehension `[f(x) for x in it if p(x)]` with one generator, whose body reads only `x` and arguments, gives:
- a value stage for `it` (unless it is an argument);
- one predicate sub-task (x, captured arguments) → bool per `if`;
- one element sub-task (x, captured arguments) → f(x), unless f is x.

Body pairs come from every element on the outer task's 6 shown inputs (at most 16 go to the search, the solver's limit). The elements on its held-out inputs are used only by the solver's own check. `map` and `filter` run their quotation on the element alone, so arguments the body reads are consed into the quotation: `pick(it) [ P ] pick(y) cons filter [ F ] pick(y) cons map`. Not attempted, and counted in the census:
- set and dict comprehensions;
- several generators;
- bodies that read an outer loop variable or sit inside another loop body;
- lambdas (sort keys, `map`/`filter` functions);
- iteration over strings.

Reductions over a loop (`sum`, `max`, `min`, `any`, `all`, `len` of a comprehension) are counted as accumulator steps. They are left to the next value stage, since each is one authoring word.

**Arm.** chain + bodies: the first run's closed-value chain (ancestors, or every waypoint when there is none), with each attempted comprehension and its iterable inserted after the nodes inside it. A chain waypoint that is the comprehension itself is replaced by the body route. The last stage searches the target from the arguments and every node. All stages compose into one program, graded by the unmodified grader. Same solver and budget as the first run (author0, `solve.sh`). **Comparison:** the first run's direct and closed-value chain rows, unchanged (deterministic). For a matched comparison, a task the chain had no waypoint for counts with its direct result ("chain or direct"), because the new arm also falls back to a single search there.

**Pilot (disclosed, band 3, not measured):** chain or direct 251 of 430, chain + bodies 271. On the 80 tasks with an attempted comprehension, 63 solved against 18 for the chain. On tasks without one, the new arm reproduced the first run's chain outcome on every task that had a chain.

**Census before any search** (from the build, train bands 4–5 / 6–8 / 9+):
- targets with a loop: 279 / 153 / 8;
- targets with an attempted comprehension: 242 / 141 / 8;
- element sub-tasks 131 / 76 / 7, predicate sub-tasks 155 / 103 / 4;
- reductions over a loop 120 / 68 / 7;
- median body pairs 56 / 43 / 50.

Exact counts are in `loops-plan.json` after the measured build.

**Prediction.** By band, composed and graded:

| band | chain or direct | chain + bodies |
|---|---:|---:|
| 4–5 | ~35% | 45% |
| 6–8 | ~17% | 30% |
| 9+ | 0 | 1–2 of 9 |

Most remaining failures will be the final glue stage, after the last loop: a reduction, `sorted`, `set`, or arithmetic on several values.

**Reading** (9+ has 9 tasks, so the reading rests on 6–8, then 4–5):
- If chain + bodies is at least 15 points above chain-or-direct in 6–8, coverage was the obstacle. A predictor of values plus loop bodies is then worth building.
- Under 5 points: telling the solver every comprehension body does not reach long tasks, and decomposition by the Python trace is the wrong shape of subgoal.
- 5–15 points: decided by 4–5, at the same thresholds.

**What would change my mind.** If the bodies are found but the glue stage dominates the failures, the shape to predict is not the per-element body but the combination step. If body sub-tasks themselves fail often despite about 40 pairs each, the Python element functions are not natural stack bodies.
