# Does searching from the previous step's program reach the next step of a chain?

**Registered December 8; nothing run yet.** A traced reference solution gives tasks along one computation. One task's expression is often an AST subtree of another's, such as `a1 - a2` inside `a0 - (abs(a1 - a2) + 1)`. When BEST has solved the smaller one with a program `p`, starting the search for the larger one from where `p` leaves the stack tests composition directly. The search then needs only the remaining steps. This record measures how many larger tasks that start reaches that a search from the arguments misses. Item 2 of the traced search-then-train brief.

## Registration

**Pairs.** Pairs are two tasks of one solution where the smaller's expression is a strict AST subtree of the larger's. The smaller must have a program that passes its held-out examples, found in round one of [traced-search-then-train](traced-search-then-train.md). The tasks are on the traced training split, which no policy here trained on; dev pairs follow once the carve is final. On the full training split, round one solved the smaller task in 124 nested pairs: in 107 only the smaller is solved, and in 17 both are (`round1/harvest-full/harvest.json`, `chains`). Restart can therefore win at most 17 pairs, and extension at most 107.

**Arms**, all with BEST's policy and search settings (beam 64 × depth 48, guard both, state cap 16,384):
- **restart:** round one's own row for the larger task, searched from the arguments with the in-run library on;
- **extend:** library off, from the stacks `p` leaves on the larger task's shown inputs;
- **extend_args:** library off, from the arguments with `p`'s value on top (`dup p`, or `over over p` for two arguments; three-argument tasks are skipped).

The extended program is the prefix followed by the beam's find, graded on the larger task's held-out examples. The prefix does not count against depth 48. (`experiments/traced_search_train/extend.py`.)

**Reading.** Each pair counts as a gain when extend or extend_args passes the larger task and restart does not, and as a loss the other way round. Extension composes when the gains are at least 10 and at least twice the losses. It is flat when the gains are under 10. Results are reported by the larger task's band and by step gap. Distinct larger tasks are reported as well, because one larger task can sit in several pairs.

**Prediction.** Extension composes, with 15–30 gains and at most 5 losses. Most gains come from pairs one step apart. Where the larger task needs the arguments again, the gains come from extend_args.

## Code and evidence

Run output: `checkpoints/traced-search-train-20261207/extend/` in the main checkout.
