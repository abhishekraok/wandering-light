# Does searching from the previous step's program reach the next step of a chain?

**Composes on the training chains (December 8), as registered.** Over 124 pairs the smaller task's program had solved, extending it solved the larger task in **26 pairs that a search from the arguments missed**, and missed 4 that the restart solved. The registered bar was at least 10 gains and at least twice the losses, and the prediction was 15–30 gains with at most 5 losses. The suffixes the beam added are short: median 2 ops, at most 22. On 24 of the 26 gained tasks, the restart ran out at depth 48 looking for a program of about 12 ops. On the final dev split's 12 pairs it gains 1 and loses 1, below the registered 2–5 (below). Dev has too few chains to say more.

A traced reference solution gives tasks along one computation. One task's expression is often an AST subtree of another's, such as `a1 - a2` inside `a0 - (abs(a1 - a2) + 1)`. When BEST has solved the smaller one with a program `p`, starting the search for the larger one from where `p` leaves the stack tests composition directly. The search then needs only the remaining steps. This record measures how many larger tasks that start reaches that a search from the arguments misses. Item 2 of the traced search-then-train brief.

## Registration

**Pairs.** Pairs are two tasks of one solution where the smaller's expression is a strict AST subtree of the larger's. The smaller must have a program that passes its held-out examples, found in round one of [traced-search-then-train](traced-search-then-train.md). The tasks are on the traced training split, which no policy here trained on; dev pairs follow once the carve is final. On the full training split, round one solved the smaller task in 124 nested pairs: in 107 only the smaller is solved, and in 17 both are (`round1/harvest-full/harvest.json`, `chains`). Restart can therefore win at most 17 pairs, and extension at most 107.

**Arms**, all with BEST's policy and search settings (beam 64 × depth 48, guard both, state cap 16,384):
- **restart:** round one's own row for the larger task, searched from the arguments with the in-run library on;
- **extend:** library off, from the stacks `p` leaves on the larger task's shown inputs;
- **extend_args:** library off, from the arguments with `p`'s value on top (`dup p`, or `over over p` for two arguments; three-argument tasks are skipped).

The extended program is the prefix followed by the beam's find, graded on the larger task's held-out examples. The prefix does not count against depth 48. (`experiments/traced_search_train/extend.py`.)

**Reading.** Each pair counts as a gain when extend or extend_args passes the larger task and restart does not, and as a loss the other way round. Extension composes when the gains are at least 10 and at least twice the losses. It is flat when the gains are under 10. Results are reported by the larger task's band and by step gap. Distinct larger tasks are reported as well, because one larger task can sit in several pairs.

**Prediction.** Extension composes, with 15–30 gains and at most 5 losses. Most gains come from pairs one step apart. Where the larger task needs the arguments again, the gains come from extend_args.

## Registration: dev pairs (December 8, before running)

On the final carve's dev split, BEST's baseline (`traced-values-20261207/best-dev.json`, 89/600) solves the smaller task in **12 nested pairs**: 10 with only the smaller solved and 2 with both. 11 larger tasks are distinct. By the larger task's band: 2: 1, 3: 3, 4–5: 7, 9+: 1. By step gap: 4 at one step, 1 at two, 5 at three, 1 at four and 1 at eleven. The pairs and arms are as above, with BEST's dev rows as `restart`. Extension can gain at most 10, so the 10-gain bar cannot apply. The dev reading is reported, not gated. **Prediction:** 2–5 gains and at most 1 loss. Fewer pairs are one step apart here than on train, and gains fall with the gap.

## Dev pairs (December 8)

`extend.py` ran on the final carve's dev split against BEST's baseline rows, at `81fb213`, under the 12 GB cap (`extend/extend-dev.json`).

| | pairs | restart | extend | extend_args | either extend | gains | losses |
|---|---|---|---|---|---|---|---|
| all | 12 | 2 | 2 | 0 (2 run) | 2 | **1** | **1** |
| one step apart | 4 | 1 | 2 | 0 | 2 | 1 | 0 |

- **Below the prediction** (2–5 gains). The gain is `a0 - (abs(a1 - a2) + 1) + 2`, extended one step from `a0 - (abs(a1 - a2) + 1)`. The loss is `a0 - (abs(a1 - a2) + 1)` itself, from a prefix three steps back that consumes `a0`, which the larger task needs again.
- **Why dev says little.** Seven of the 12 pairs come from one solution (`count-the-number-of-houses-at-a-certain-distance-ii`). Ten have three arguments, so extend_args cannot run on them. Eight are three or more steps apart. On train, gains fell with the gap: 16 at one step, 6 at two.
- **For the loop:** extension needs a way to keep the arguments a later step uses. extend_args covers one or two arguments; three-argument tasks need a general `dup`/`pick` prefix.

## Training chains (December 8)

`extend.py` ran on the second carve's 2,927 training tasks with round one's rows, at `5b72e28`, under the 12 GB cap.

| | pairs | restart | extend | extend_args | either extend | gains | losses |
|---|---|---|---|---|---|---|---|
| all | 124 | 17 | 33 | 21 (89 run) | 39 | **26** | **4** |
| one step apart | 56 | 12 | 25 | 13 | 27 | 16 | 1 |

- **Where the gains are.**
  - By the larger task's band: 0–1: 1, 2: 7, 3: 7, 4–5: 10, 6–8: 1, 9+: 0.
  - By step gap: 16 at one step, 6 at two, and 4 at zero, where the larger task only wraps the smaller value in a list or tuple.
  - By arm: 15 from extend alone, 4 from extend_args alone, and 7 from both.
  - Examples: `dup mul` then `1 add` for `int(a0) ** 2 + 1`; a filter-and-sum for `sum([v for v in a1 if v % 2 == 0])`; `abs(sum(a1) - a2)` from `sum(a1) - a2`.
- **The losses.** Three of the four are in band 6–8, where extension solved 2 pairs against the restart's 4. One pair has three arguments, so extend_args was skipped. Two are tuple outputs built around the smaller value, which the restart found with a 9-op program from the arguments. One is a library fit of a 5-op program.
- **Limits.**
  - The prefix is free against depth. The suffixes are short and the restart failed well inside depth 48, so depth does not explain the gains.
  - Extension ran with the library off and the restart with it on.
  - Pairs share solutions, but each of the 26 gains is a different larger task.
  - In 8 pairs an extended program fit the shown examples and failed held-out. In one of the 8 the other extension solved the task.
  - The tasks are training tasks, searched only: no policy trained on them.

**What this suggests for the loop.** The 26 programs are training tasks BEST cannot solve from the arguments, 11 of them in bands 4–5 and above. Adding extension to the harvest would put longer programs into round two's training data. That is a new arm, to be registered in [traced-search-then-train](traced-search-then-train.md) before it trains.

Output: `checkpoints/traced-search-train-20261207/extend/extend-train.json`, with its figure, `extend-train.png`, beside it. The run started at `5b72e28`. The JSON records `24de47b` because the commit is read at the end of the run, and those two commits differ only in a hypothesis file.

## Code and evidence

Run output: `checkpoints/traced-search-train-20261207/extend/` in the main checkout.
