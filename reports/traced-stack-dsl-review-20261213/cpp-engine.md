# Claude review of `codex/traced-stack-dsl` at `343b4cc`: C++ search engine

Opus 5.5 subagent, 2026-12-13, read-only. Kept as received.

Written by Claude

## Verdict
I found no P1. Within its bounds the C++ VM computes a strict subset of the Python reference, so it can only lose solutions; it cannot accept a wrong one. Every native entry point replays its result through `stack_pbe.run_program` on all shown pairs before returning it. Nothing below could have raised a reported dev number. P2-1 could have lowered the 30.83% beam number.

I checked these against `stack_machine.py`, by reading only:
- **Semantics.** Hash-consing makes `eq?` structural. `div` floors like Python's `//`. Bool and Int stay distinct. Literals and brackets are exempt from capture under a mark, as in Python. `ifte`/`fold`/`map`/`filter` arity and type guards match.
- **Fuel.** C++ charges like Python: 1 per op or literal, and combinators 1 plus their bodies. Packed quotations charge their token count.
- **Memory safety.** I found no out-of-bounds access or overflow. Fixed arrays (192 list items, 32 stack height, 4 probes, path buffers) are bounded by checks at entry. `stacks[0].value == bad` is never dereferenced. Unsigned budget subtractions cannot underflow.
- **Threads.** There are none and no shared mutable statics.
- **Determinism.** Every sort uses a strict total order with ordinal tie-breaks. Randomness is seeded splitmix. There is no wall clock, and the frozen config has `max_task_seconds: 0.0`.
- **Held-out data.** The C++ side sees only the wire. `traced_stack_solve.py:719,754` passes only `inputs`/`outputs` to workers.
- **Known fuel trap.** Each word gets fresh fuel here too (`traced_stack_native.cpp:953-955`). Under the frozen config the beam total is at most 6 × 2048 = 12,288, well below the grader's 100,000. Join, reduce and meet are also under 100,000, so the trap cannot produce a program the grader rejects.

## P2
1. **A full arena silently ends the search and is reported as "exhausted"** (`traced_stack_native.cpp:99-101,125-127,212-214,1279`).
   - With `arena_size: null`, each search gets 604,096 value cells and as many stack cells, and never frees any.
   - Each macro op adds roughly one stack cell. At 230k attempts × 3 probes, list-heavy tasks plausibly fill the arena early.
   - After that, every new state returns `bad` and counts as an illegal move, so the remaining budget is burned and the call returns `-1`.
   - The stats exist (`value_refusals`, `stack_refusals`), but `traced_stack_solve.py:417-427` never passes `stats=`, so no run recorded how often this happened.
   - Effect: the beam number can only be too low. Meet, frame, join and mutate share this behaviour.
2. **The C++ engine is effectively untested in CI.**
   - Every native test module skips when `build/traced_stack_native.so` is absent (`tests/test_traced_stack_native.py:21-24`, and the same in the meet, join, frame and reduce tests). `.github/workflows/python-package.yml` has no build step, so they never run there.
   - The differential test (`:54-107`) is small: 48 random programs of at most 6 tokens, 7 stacks, fuel 64.
   - It checks one direction only: what C++ accepts, Python agrees with.
   - Nothing compares C++ fuel spent against Python's cost.
   - Before landing, add a build to CI and a much larger differential fuzz over values, fuel and combinators.
3. **The per-layer state cap fills in generation order, before ranking** (`traced_stack_native.cpp:1106-1110`).
   - Children are added parent by parent until `next_level.size() == max_states`; everything later is dropped unranked.
   - With width 400, 30,000 states and about 200 words, only the first ~150 parents' children compete. The advertised width overstates the search.
   - Goal matching still runs on dropped children, so it only lowers quality. It is deterministic.

## P3
- **Stricter bounds than Python, each a silent loss of solutions:**
  - int64 overflow is rejected (`:288-299`), and `INT64_MIN / -1` too.
  - Stack height is capped at 32 (16 for the primitive search).
  - Lists are capped at 192 items, nesting depth 12 and 1,024 total atoms.
  - Calls may nest 12 deep (`:606`) against about 16 in Python.
  - Each word gets 2,048 fuel.
  - At most 16 shown pairs, otherwise the search returns None.
  - Python inputs beyond these bounds return None before any search.
- **When replay rejects a native match, the search ends instead of resuming** (`traced_stack_native.py:724-729`, `:323-326`; meet, frame, mutate and join do the same). Rare, given the subset property.
- **A bracket symbol in input data executes differently.** The adapter accepts `Sym("[")`/`Sym("]")` (`traced_stack_native.py:265`). C++ executes them inside a body (`cpp:610-611`). Python's `run_body` uses the full-52 `OP_BY_NAME`, which has no brackets (`stack_machine.py:706-708,307-309`), so it errors. `parse_stack` never produces these; replay would catch it.
- **The packed and unpacked quotation paths differ.** Unpacked pushes every quoted token, so it hits the 32-height cap. Packed builds the list directly and does not (`cpp:183-184` vs `502-513`). `compile_quotes` therefore changes the search space, though the test asserts identical behaviour.
- **Fixed caps return an ordinary `-1`:**
  - meet stops after 512 verifies (`meet.inc:61`);
  - frame stops after 128 (`frame.inc:5,76`);
  - the transition caches stop at 350k, 240k and 160k entries, which affects speed only.
  - The primitive search reports no stats at all.
- **Build fragility.** The build uses `-Werror` with whatever `c++` is on PATH (`traced_stack_native.py:49-59`) and triggers lazily inside spawned workers. A newer compiler warning would break every arm at runtime.

## Minimal landing for the beam engine
- **`wandering_light/traced_stack_native.cpp`** (1,444 lines), cut to about 1,280:
  - drop the reduce export (`1401-1437`) and the four trailing `.inc` includes;
  - optionally also drop the primitive search (`398-477`, `1214-1237`).
- **`wandering_light/traced_stack_native_best.inc`** (184): only if best-first is kept.
- **`wandering_light/traced_stack_native.py`** (831): `search`/`_engine` can go with the primitive search, about 50 lines. `apply_words` is needed only by the other modules.
- **`tests/test_traced_stack_native.py`** (370).

**Droppable unless the 59% portfolio lands:**
- C++: `traced_stack_native_{reduce,mutate,meet,join,frame}.inc`, 349 + 278 + 188 + 418 + 254 = 1,487 lines.
- Python callers: `traced_stack_{reduce,mutate,meet,join,frame}.py`, 320 + 202 + 443 + 297 + 265 lines.
- Their tests: 75 + 125 + 51 + 56 + 45 lines.

## What I did not read
- The search logic inside the Python callers (meet, join, frame, mutate, reduce, views, construct and the other `apply_words` users). I read only their ctypes calls, buffer sizes and replays. The buffers fit the C++ writes: meet `depth+1`, frame `depth`, mutate `depth`, reduce `max_depth`, join 168.
- `experiments/traced_values/stack_decoder.py`.
- The meet, join, frame and reduce test bodies.
- Which config produced the 30.83%. I assumed the plain `authoring` beam.
- The dev split's maximum number of shown pairs against the 16 cap. `traced-world-dev.jsonl` is not the task file, and I stopped looking.

I built and ran nothing.
