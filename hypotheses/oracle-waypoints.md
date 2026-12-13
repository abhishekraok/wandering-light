# If the solver is handed the reference trace's intermediate values, how many long traced tasks become solvable?

**Follow-up (loop bodies, December 12): with every comprehension body handed over too, 6–8 rises from 15.5% to 23.6% and 4–5 from 42.1% to 49.3%; undecided by its registration, see the last two sections.** **Not worth building a waypoint predictor on closed traced values (December 12), as the registered 9+ reading says.** Handed every true intermediate value the trace recorded, the author0 search solves **0 of 9** 9+ tasks with the full chain (1 of 9 with the best single waypoint), against 0 of 9 directly. In 6–8 the chain solves **30 of 220 (13.6%) against 20 (9.1%)** directly, +4.5 points, well short of the predicted 28%. In 4–5 the gain is real: 205 against 142 of 596 (34% against 24%). Four times the search work without waypoints gains 0 in 6–8 and 6 in 4–5, so the 4–5 gain comes from the waypoints, not from extra search. The dominant obstacle is coverage, not stack-unnaturalness: the trace records a value only where it has a closed expression, so the last waypoint is still several Python operations short of the target (in 6–8, a median of 5 steps when the final stage fails against 2 when it succeeds), and 84 of the 85 failed final stages in 6–8 and 9+ are more than one operation away from what was handed over. 46 of 220 tasks in 6–8 have no waypoint at all. Waypoints from closed traced values are too coarse; a predictor would need values inside loops and comprehensions, which the tracer drops. The full frozen system (secondary, its learned parts fitted on this split) gets closer but also stays under the bars: chain 2 of 9 in 9+ and 79 against 60 of 220 in 6–8, with stages that fit their 6 shown examples but compose into programs that fail held-out as common as missing stages.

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

## Follow-up result: loop bodies add 8 points in 6–8 and 7 in 4–5 (December 12)

Registration committed at `fdd3839`. Build, one author0 solve of the 2,200 stage tasks (240 s, CPUs 8–15, 12 GB cap) and scoring ran after it; the scores were regenerated from the clean commit `9f3c7f2`, whose build reproduced the solved payload byte for byte (sha256 `c9972d2e…`). Composed and graded, per band:

| band | tasks | with an attempted comprehension | direct | closed-value chain | chain or direct | **chain + loop bodies** | either chain arm |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4–5 | 596 | 243 | 142 (23.8%) | 205 (34.4%) | 251 (42.1%) | **294 (49.3%)** | 302 (50.7%) |
| 6–8 | 220 | 139 | 20 (9.1%) | 30 (13.6%) | 34 (15.5%) | **52 (23.6%)** | 57 (25.9%) |
| 9+ | 9 | 8 | 0 | 0 | 0 | **1** | 1 |

![Solve rate with loop-body waypoints](../checkpoints/oracle-waypoints-20261212/loops-figure.png)

- **Paired** against chain or direct: 6–8 gains 25 and loses 7 (sign test p = 0.002); 4–5 gains 54 and loses 11 (p < 10⁻⁷). The losses are tasks where a body stage fails and the closed chain, which searched the whole comprehension as one value, did not.
- **Stages found, not composed: none.** Every found body composes through `map`/`filter` with captured arguments consed into the quotation. 8 tasks in 4–5 and 6–8 compose into programs that fail even the outer shown examples: the body search saw only its first 16 pairs and overfit them (`[num for num in a0 if num % a1 != 0]` became an odd-number test that ignores `a1`).
- **The one 9+ solve:** `[x for x in a0 if x >= 0][::-1] + [x for x in a0 if x < 0][::-1]`.

**Shape census** (from `loops-plan.json`; long tasks 4–5 / 6–8 / 9+):

| subgoal shape | 4–5 | 6–8 | 9+ |
|---|---:|---:|---:|
| plain value stages (closed waypoints, loop iterables, final) | 893 | 410 | 32 |
| per-element functions (map bodies) | 138 | 81 | 8 |
| predicates (filter bodies) | 157 | 109 | 6 |
| accumulator steps (sum/max/min/any/all/len of a loop; left to a value stage) | 124 | 76 | 8 |
| other loops, not attempted: lambdas (sort keys, map/filter functions) | 27 | 15 | 0 |
| set or dict comprehensions | 18 | 5 | 0 |
| loops over strings | 5 | 9 | 0 |
| bodies reading an outer loop variable, or nested in another body | 3 | 4 | 0 |
| targets with any loop | 284 | 158 | 8 |
| targets not re-traced (a string-valued intermediate) | 4 | 4 | 0 |

- **Outside variables are common and expressible.** 38 of 81 element bodies and 39 of 109 predicates in 6–8 read an argument besides the element. mark-28 can express all of them: `map` and `filter` run the quotation on the element alone, and consing the values into the quotation gives them to it. Only bodies that read another loop's variable (7 in all) would need the capture built inside the outer body, and those were not attempted.
- **Pairs per body:** median 56 / 39 / 50 pairs on the shown and held-out inputs together, against 6 shown examples for the outer task; the search sees at most 16.

**What fails now (6–8, chain + loop bodies)**, 220 tasks:

| outcome | all | with an attempted comprehension |
|---|---:|---:|
| solved | 52 | 39 |
| an element or predicate body not found | 52 | 52 |
| a value stage not found | 48 | 21 |
| final stage not found | 34 | 10 |
| every stage found, composition fails (held-out, or shown after the 16-pair cap) | 30 | 17 |
| not re-traced | 4 | 0 |

- **On loop tasks the bodies dominate**, and the bodies that read an outside argument fail most. Over 6–8 and 9+, closed element bodies were found 36 of 45 times and closed predicates 67 of 75. Element bodies with captures were found 20 of 44 times, and predicates with captures 18 of 40. Most of the capture failures index a captured list by the loop variable (`[a1[i] - a1[i - 1] for i in range(1, a0)]`, `a1[i] != sorted(a1)[i]`). mark-28 has no indexing, so the body must walk the list.
- **Loop iterables are the next obstacle.** Of the 24 loop tasks in 6–8 and 9+ stopped at a value stage, 17 stop at the iterable: `range(a0, a1 + 1)`, `range(0, len(a0), 2)`, `set(a1)`, `sorted(a0, reverse=True)`. Building a range is long in mark-28.
- **On tasks without a loop, nothing changed**, by construction: the new arm reproduced the first run's chain outcome on every one of them that had a chain.

**Three that became solvable** (chain or direct failed):
- `sum((x ** 2 for x in a0 if x % 2 != 0))` (6 steps): `dup [ 1 1 add over over div mul sub 1 eq? ] filter [ dup mul ] map 0 [ add ] fold swap drop`.
- `sum([time for time in a0 if time >= 0]) // len([time for time in a0 if time >= 0])` (6): two filters, a sum and a count.
- `sum((a0[i] for i in range(len(a0)) if i % 2 == 0))` (8): the iterable `range(len(a0))`, a predicate on the index, and an element body that indexes the captured `a0`.

**Three that did not:**
- `[a1[i] - a1[i - 1] for i in range(1, a0)]` (6–8): the element body has to index a captured list twice.
- `sum(((2 * i - 1) ** 3 for i in range(1, a0 + 1)))` (6–8): the closed body `(2i − 1)³` was not found within four authoring words.
- `sum((a0[i] for i in range(0, len(a0), 2))) - sum((a0[i] for i in range(1, len(a0), 2)))` (9+): the iterable `range(0, len(a0), 2)` was not found.

**Reading against the registration.** Chain + bodies is **8.2 points** above chain-or-direct in 6–8 (23.6% against 15.5%). That is in the registered 5–15 band, so 4–5 decides, where the gain is **7.2 points** (49.3% against 42.1%), also in the 5–15 band. The registration did not say what happens when both bands land in the middle. Read strictly, it is **undecided**: neither the 15-point bar for "worth building a predictor" nor the under-5 bar for "wrong shape" is met. The prediction was about right for 4–5 (45%) and for 6–8 (30% predicted, 23.6% measured). It was wrong about where the failures go: the glue stage is not the main one; the bodies are. **What changes:** the Python trace's loop structure is a real but modest help. Per-element functions that read captured lists, and ranges, are long in mark-28. A subgoal shape that matches the stack language would beat one copied from Python. For example, "walk two lists in step" is a body shape the trace cannot offer.

**Limits.**
- One solver (author0, four words per stage) at the first run's budget. Bodies get one search each, so a long chain spends more search in total than one direct search.
- Body search sees at most 16 pairs, and the first 16 can overfit (8 tasks).
- Reductions were not searched as fold steps, since each is a single authoring word. Lambdas, set and dict comprehensions, string loops and nested-loop bodies were not attempted (86 loops in 4–5 and 6–8).
- Re-tracing evaluated the closed expression, not the original solution. For these tasks that is the same computation, since only closed values became tasks, but it is an inference from how the tracer works, not a rerun of the tracer.
- The 9+ band has 9 tasks.

Code: [loop_waypoints.py](../experiments/traced_values/loop_waypoints.py) (`build`, `score`). Run output in `checkpoints/oracle-waypoints-20261212/`: `loops-plan.json` (census, per-target schedule), `loops-stages.jsonl.gz` and the solver's `loops-stages.json`, `.rows.jsonl` and `.time`, `run-loops.log`, `loops-build.out`, `loops-scores.json` (per task, with composed programs), `loops-score.log` (each program logged before grading) and `loops-figure.png`.

## Follow-up: stack-native waypoints (registered December 13, before any measured run)

**Question.** Both runs above took their waypoints from the *Python* reference solution, and both stopped at shapes that are long in mark-28 (ranges, indexing, bodies with captures). Methods that work hand the search subgoals native to its own language: the whole executed state, one per example. So: cut a known *stack* program into pieces, hand the search the full stack after each piece on every shown example, and measure the solve rate against the number of pieces. That is the ceiling a perfect predictor of stack states would reach on this engine, and the spacing it needs. Training split only; dev and test are not opened.

**Tasks and witnesses.** The 1,911 training tasks that have a verified stack program ("witness") in `traced-stack-dsl-20261208/expert-labels/stack_pbe_traced_expert_v1_train.jsonl.gz` (see [traced-expert-witness-training](traced-expert-witness-training.md)), graded on their copy in `payloads-test-carve/stack_pbe_traced_v1_train.jsonl.gz` (the examples match on all 1,911). Witnesses are in base ops, with the authored macros expanded, so constants built from `0` and `1` make them long: median 21 ops, 90th percentile 141, maximum 814.

**Cuts.** A witness is cut only where no quotation is open (bracket depth zero), so a `map`, `filter` or `fold` body is never split.
- **k = 1, 2, 3, 4:** exactly k pieces, chosen to minimise the sum of squared piece lengths in base ops. k = 1 is the direct search.
- **L = 6:** the fewest pieces with none over 6 ops; a quotation longer than 6 stays one piece. Why 6: on the 242 witness tasks of the tuning slice, the 28-op beam at 250k attempts and width 1,024 returns shown-fitting programs of median 5 base ops (90th percentile 10, maximum 12); at width 4,096 none is over 6. The learned-words beam reaches median 8. So 6 keeps most pieces inside what the weaker library finds at full budget. Median pieces at L = 6: 4 (90th percentile 13, maximum 44).

Waypoint i is the stack after pieces 1..i on each of the 6 shown inputs (the unmodified interpreter, `stack_pbe.run_program`). Sub-task i searches from waypoint i−1's stacks to waypoint i's, on the shown examples only.

**Eligibility, before any search** (`plan.json` in the run directory, from `waypoints plan`):

| band | witnesses | can make 2 pieces | 3 | 4 | one unsplittable segment over half the ops | some piece over 6 ops at L = 6 | median pieces at L = 6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0–1 | 394 | 391 | 382 | 354 | 57 | 85 | 3 |
| 2 | 605 | 605 | 590 | 554 | 123 | 188 | 3 |
| 3 | 370 | 370 | 362 | 350 | 105 | 180 | 4 |
| 4–5 | 429 | 429 | 416 | 409 | 152 | 301 | 5 |
| 6–8 | 110 | 110 | 108 | 107 | 35 | 97 | 8 |
| 9+ | 3 | 3 | 3 | 3 | 1 | 3 | 7 |
| all | 1,911 | 1,908 | 1,861 | **1,777** | **473** | **854** | 4 |

Cut points are plentiful, because plumbing and constant-building sit at depth zero: only 134 witnesses cannot make 4 pieces. The binding limit is the loop body. **473 witnesses (25%) have one quotation-and-combinator segment longer than half the program**, and 854 (45%) keep a piece over 6 ops at L = 6, rising to 97 of 110 in 6–8. Cutting at depth zero leaves the loop body to be found whole.

**Engine and budget.** The C++ beam of [learned-library-words](learned-library-words.md) (`experiments/learned_words/beam.cpp`), seed 0. Total work per task and arm is **B = 250,000 attempts**, split evenly: each of n stages gets B/n.
- **Libraries:** the 28 ops (width 1,024) and the 28 ops plus the frozen first 64 words of `learned-words-20261212/arm2-r3-words.json` (width 4,096). These are the widths chosen for 250k in that record.
- **Width per stage: width/n, at least 64** (`--width-rule scaled`). A level of the beam costs about width × actions attempts, so dividing budget and width together keeps the depth a stage can reach equal to the direct search's. With a fixed width, a stage at B/4 would reach about a quarter of the depth, and the curve over k would mix spacing with starved stages. The tuned widths point the same way: for 28 ops the chosen width grew from 1,024 at 250k to 4,096 at 1M. The rule is written into each result's provenance (`width_rule`), and every row records its stage width. `--width-rule fixed` is kept for a check.
- **Engine change 1, best partial program:** the beam now also returns its best kept node, by its own ranking (stack distance, then length, then a seeded path hash) over all depths, when it does not find the program. The control needs this. It is bookkeeping only. The beam already starts from any stack of up to 32 values.
- **Engine change 2, goals of several items are scored by value.** Before, when the goal stack held more than one item the beam scored only stack height, the kind of the top item and list length, so the oracle's interior waypoints (most hold two to four values: inputs kept under partial results) would have been searched nearly blind while the control's one-value goals were not. Now such a goal takes the beam's existing per-value distance (`value_distance`, the one the one-item score uses) position by position from the top of the stack, plus 32 for each item one stack has and the other lacks (32 is the value distance between items of different kinds). Recorded in each result's provenance (`scorer`).
- **One-item goals are unchanged.** The new code runs only when some probe's goal has more than one item; otherwise the original code path runs. A unit test pins program, termination, attempts, depth and best partial on six single-output searches recorded before the change (`e1d3ef2`), and they match. In the smoke runs before and after the change, all 50 direct and control rows (one-item goals) are identical; 2 of 40 oracle rows changed. Direct and control therefore score exactly as in [learned-library-words](learned-library-words.md).

**Arms** (per library):
1. **direct** (k = 1): the task itself at B.
2. **oracle k = 2, 3, 4, L:** every sub-task searched at B/n, all of them even when an earlier one fails, since each starts from a true waypoint. The program is the concatenation of the found pieces, graded on shown and held-out examples by the unmodified `stack_pbe_eval.grade`.
3. **control k = 2, 3, 4, L** (no waypoints, same total work, n = k or the witness's L-piece count): stage 1 searches the task at B/n. If it fails, stage 2 searches from the stacks that stage 1's best partial program reaches, towards the task's outputs, and so on. A found stage ends the chain; the program is the partial prefixes plus the found program. This is the "execute and search again" loop that the literature found explains most of the gain other systems credit to predicted subgoals, so the oracle is read against it.

**Readouts** (`result.json`, rows in `result.rows.jsonl`):
- solve rate per library, arm and k: over eligible tasks, by trace-step band, by witness length (1–10, 11–20, 21–40, 41–80, 81+ ops), and on the **matched set**, the 1,777 tasks with at least 4 pieces, where every arm sees the same tasks;
- per-piece find rate against piece length, split by the waypoint's stack height (1 against 2 or more). It is reported pooled, and within groups of equal stage budget, stage width and piece length (`summary.height_ratio`);
- where chains break: a piece not found (only the first, only the last, one in the middle, several), all found but the program fails held-out, or fails shown (an engine–interpreter mismatch);
- eligibility as in the table above;
- determinism check: on the 275 witnesses of at most 6 ops, oracle L and control L are the direct search again and must match it row for row.

Comparisons are paired, with a two-sided sign test.

**Changed after the Codex review of `c9d7c06` (December 13, before any measured run).**
- **Control continuation:** the beam ranks partial programs on 4 probe examples, but tasks have 6 shown. A later stage now continues from the best-ranked of the beam's 16 best kept partial programs that runs on all 6 shown stacks. If none runs, it continues from the unchanged stacks. A partial that fails to replay no longer leaves the row ungraded.
- **One-stage arms search the task itself:** direct and a one-piece oracle L search the task's inputs against its outputs, with no witness replay, so they equal one-stage control L by construction. Every oracle chain's last piece targets the task's own outputs; whether the witness reaches them is recorded.
- **Engine stops:** a stage that the engine stopped by its time guard or an error did not spend its attempts. The arm is then ungraded (`incomplete`), not counted as a miss, and the stage keeps its termination in the row.
- **Cohorts:** a rate counts only rows that are eligible at that k and graded. The control at k is included only for tasks the oracle can cut into k pieces. Each paired comparison uses the tasks eligible and graded in both arms, and records how many tasks it dropped. The matched set is, per library, the tasks with at least 4 pieces that are graded in every arm.
- **Piece find rates** count every stage search that finished, whether or not the composed program could be graded.
- A witness missing from the payload, or one whose inputs or outputs differ from the payload's, is recorded as a caveat. None occurs among the 1,911. `plan.json` now records the witness digest, settings, commit and dirty flag.
- **Engine fix:** after a time-guard stop, the beam could report a best node it had not yet stored. Nodes are now listed only after they are stored.

**Changed after the second Codex review of `6347986` (December 13, before any measured run).**
- **Completed searches are an allow-list:** only `found`, `budget` and `exhausted` count as stage searches that ran to their end. Any other termination (time guard, VM table, `unsupported` stacks, an engine error, or one added later) leaves the arm ungraded and keeps its stop reason in the row. Only completed stages enter the piece find rates.
- **The control continues only from stacks the engine can read:** the chosen partial must also leave all 6 shown stacks within the engine's input limits. The check is the engine's own example reader, so the limits are not copied into the driver. If no partial qualifies, the next stage starts from the same stacks.
- **Piece find rates at matched budgets:** the height comparison is reported within groups of equal stage budget, stage width and piece length, as well as pooled. The decision rule above reads the within-group ratio, weighted by group size.
- Results are written as in `run.py`: never over an earlier result (a timestamped name beside it), and rows and summary appear together only when the run completes. The beam seed (0, `--seed`) is recorded from the value passed to the beam, in the provenance and in every row. Only control stages with a successor ask the engine for partial programs, so other callers, `run.py` among them, get the same rows as before.

**Changed after the third Codex review of `21931a9` (December 13, before any measured run).**
- The within-group height ratio matches pieces on their exact length. The display table still pools lengths of 16 or more ops; the ratio does not.
- A waypoint of height 0 (empty stack) is in neither height class. It is left out of the ratio and counted apart (`height_0_pieces`).
- Before a partial's stacks are formatted, the control walks them against the engine's own limits (read from the engine) and stops at the first excess, so an oversized list is rejected without being serialised.
- A `--seed` outside the unsigned 64-bit range is rejected before any search starts.

**Prediction** (matched set, solved on held-out):

| library | direct | oracle 2 | oracle 3 | oracle 4 | oracle L | control 2 | control 4 | control L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 28 ops | 19% | 25% | 25% | 24% | 20% | 20% | 20% | 19% |
| + 64 learned words | 37% | 45% | 45% | 44% | 39% | 39% | 39% | 38% |

The k = 1 numbers come from the earlier 250k reads on the 242 witness tasks of the tuning slice (18% and 35%); the learned words were mined on the rest of train, which gives that arm a small in-split lift. In 6–8 (107 matched tasks) I expect at most 6% for 28 ops and 12% with learned words at the best k.

Reasons, in order of weight:
1. **Interior pieces get a weaker score than the final one.** The several-item score compares values position by position, but it lacks the one-item score's search over which slot holds the answer and its ordering term across examples, and an extra item on top misaligns every position below it. I expect pieces with a several-value waypoint to be found at about two thirds the rate of one-value pieces of the same length.
2. **A chain succeeds only if every piece is found**, so with n pieces the success is roughly a product of n find rates. Small k gains, large n loses: oracle L is no better than direct.
3. **The hard part stays whole**: a quarter of the witnesses are dominated by one loop segment that no depth-zero cut can split.
4. Each piece fits only its 6 shown stacks exactly. I expect 15–25% of all-found chains to fail held-out, rising with k.
5. The control gains a point or two: a partial program the beam ranks best rarely lies on a solution path.

**What would change the plan.**
- **Oracle at its best k at least 15 points above direct and 10 above the control at the same k**, in either library, with sign test p < 0.05: stack-state subgoals are worth predicting. The best k, or L, sets the spacing a predictor must reach.
- **Oracle within 5 points of the control at every k**: hand-over of true stack states buys no more than re-searching from the beam's own best guess, so do not build a stack-state predictor for this engine.
- **In between, decided by the piece find rates.** This reads the within-group ratio (`height_ratio.within_groups`): the find rate of several-value pieces over that of one-value pieces, compared within groups of equal stage budget, stage width and piece length, weighted by group size. If several-value pieces are found at under half the rate of one-value pieces, the score for interior states is still the bottleneck: improve it (slot alignment, ordering) and rerun the oracle arms before deciding. If they are found at similar rates and chains still break, the subgoals themselves are the limit.
- **Spacing:** a peak at k = 2–3 that falls by L means sparse waypoints. A curve still rising at L means dense ones, so a predictor must emit many states.
- If more than a third of all-found chains fail held-out, the pieces overfit 6 examples, and a predictor needs more examples per subgoal or a check.

**Limits known now.**
- **Selection:** witnesses exist only for tasks some search already solved (the Codex native search with the 133 authored macros), so these 1,911 are easier than train as a whole (bands 6–8 and 9+ keep 110 of 220 and 3 of 9). The ceiling holds for solvable tasks, not for the ones nothing solves.
- **One witness per task**, chosen by fewest macro words, then fewest base ops, and macro-expanded. Pieces follow that route; another solution would cut elsewhere, and cuts can fall inside a macro's expansion.
- **The several-item score is new and untuned**: position-by-position alignment from the top and the 32-per-item penalty were set by rule, not chosen on data. It affects only the oracle's interior pieces; the piece find rate by stack height measures how much it still costs.
- Waypoints are full stacks on the shown examples only; held-out examples are used only for grading.
- One seed. The engine is deterministic at an attempts budget, so a rerun repeats every row. Seed spread is not measured.
- The learned words were mined from found programs on the non-tuning train tasks, which include most of these witness tasks. That lifts every learned-words arm alike.
- Stage widths go down to 64 at large n: at L, long witnesses get many narrow, cheap stages.
- The engine charges fuel per word (2,048) and the interpreter per program (100,000). A piece the engine accepts could fail when run, which shows as "fails shown".
- The 9+ band has 3 witnesses.

**How to run** (not run yet). From a synced checkout of this branch at the registration commit: `checkpoints/stack-native-waypoints-20261213/launch/run.sh <checkout>` (optionally `CPUS=8-15`). Eight workers under `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0`, all output in that run directory. Estimated wall time is 1 to 1.5 hours at a load average near 50, 2 hours at most. That assumes a budget-exhausted 250k search takes 0.9 s with 28 ops and 1.2 s with learned words (the earlier train reads at that load), and at most 9 × B per task and library. Plumbing smoke runs (5 tasks, 1,000 attempts, December 13): `smoke.*` with the code of `536c9f5` (before the scorer change, run just before that commit), 90 rows in 10 s; `smoke2.*` at `039b141` (after it), 90 rows in 17 s. After the review fixes and the merge with `main`: `smoke3.*` at `a3c2077`, 90 rows in 7 s; `plan.json` regenerated there with its provenance (same counts). After the second review: `smoke4.*` at `2a089f8`, 90 rows in 11 s. After the third: `smoke5.*` at `ab0b09b`, 90 rows in 8 s.

Code: [waypoints.py](../experiments/learned_words/waypoints.py) (`plan`, `solve`); engine change in [beam.cpp](../experiments/learned_words/beam.cpp) and [beam.py](../experiments/learned_words/beam.py); tests in [test_stack_waypoints.py](../tests/test_stack_waypoints.py).
