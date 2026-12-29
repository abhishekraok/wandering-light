# Can a solver learn to compute structured answers in parts?

## Before inferring the components of a result

A program that returns a structured object can
make two different computations look like one
hard induction problem. Ask the same solver for
each component independently. Then let it use
one answer as an argument for the next. The
output examples themselves teach that new
argument. At execution time the first computation
must reconstruct it.

[Earlier reuse](traced-reusing-answers.md) used
other requests as inputs. [The indexed method](traced-solving-inferred-questions.md#a-small-reserve-pays-on-excluded-sources)
infers one rule for every position. Here use
only the current output and allow distinct rules.
This is a test of factorization and intermediate
supervision. It does not require the learner to
infer which original code produced the examples.

* Start from the frozen one-pass PCG policy on
  each excluded training fold and use tune as
  a separate diagnostic. Use ordinary 100k
  search and the independent 100k indexed
  proposals as controls. Consider list outputs
  with at least one displayed length of two or
  more. Split each example after its first or
  before its last item, at a common distance
  of two from either end, at the halfway point
  or at an input list's length. Require two
  nonempty pieces throughout. When a piece is
  always a singleton, also try returning its
  content directly as a scalar. For constant
  lengths up to eight, try one function per
  position. No inferred boundary at deployment
  is required. Return one executable program
  concatenating the results.
* Let one search see the other piece as an
  input. Try either order, as well as
  independence. For more than two positions
  keep independent solutions. Also test fixed
  operation prices with the same vocabulary.
  Use up to 10k or 50k attempts for each
  subquestion with the normal joins, caching
  repeated identical questions in this diagnostic.
  A solution that accesses the extra argument
  must receive the answer computed by the first
  program on the actual input. Test the compiler
  on signed, singleton and nested examples.
  Replay complete programs on every shown pair.
  Freeze before independent grading.
* Compare first by summed search prices with
  ties favoring fewer components and independence.
  Score extra correct and wrong answers on prior
  blanks, coverage under perfect selection
  including earlier errors, and gains beyond
  the union of ordinary and indexed search.
  Separate any benefit from using the intermediate
  answer itself. On excluded sources require 0.25
  points on earlier blanks or one point there on
  4+ to pursue routing at a fixed cost. Seek an
  answer selector for at least one point of
  potential overall beyond the union. Expect the
  clearest signal in fixed-width outputs. No
  timing, dev or test claim. Local evidence
  under `checkpoints/learning-value-20261221/`,
  prefix `d28ez`. 2026-12-29 Pacific.

## Fixed components help more on tune than on excluded sources

![Solving separate parts with a learned price policy](../reports/learning-value-20261221/separate-output-components.png)

**Stop before timing.** Perfect selection
across all variants could add 0.15 points on
unanswered requests on excluded sources,
0.42 on 4+. Even allowing repairs, the ceiling
was 0.49 points overall. The corresponding
tune ceilings were 0.69 on blanks and 1.37
including repairs. Training tune alone would
have suggested going further.

| Attempts per part | Prices | Visible fit | Extra possible | New on blanks | Wrong on blanks | 4+ gain |
|---|---|---:|---:|---:|---:|---:|
| 10k | Fixed | 11.93% | 0.05% | 0.00% | 0.39% | 0.00% |
| 10k | Learned | 12.71% | 0.39% | 0.10% | 0.44% | 0.28% |
| 50k | Fixed | 12.76% | 0.15% | 0.05% | 0.44% | 0.14% |
| 50k | Learned | 13.30% | 0.49% | 0.15% | 0.44% | 0.42% |

* These are shares of all excluded requests
  except the last column, which uses 4+ only.
  Visible fits come from the 14.47% eligible.
  Extra possible counts a correct program absent
  from both the ordinary and the two independent
  [indexed searches](traced-learning-a-recurrence.md#extra-answers-ignored-the-previous-state).
  Their union solved 77.45% with perfect choice.
  Blanks are requests without any submission in
  those searches. First choice on blanks is by
  summed cost with the stated tie breakers.
* Fixed width accounted for 8.77% of all requests
  and 0.39 points of the 0.49 point ceiling.
  Reading the other component was necessary
  for 0.10 points in this pool. The dependence
  is on a computed value, with no output provided
  at execution. A program per position for
  longer products added no unique success.
  Fixed prices retained all learned words.
* Checked the compiler in both directions
  including nested lists, froze visible proposals
  and independently replayed every distinct
  submission. See `d28eztoy.log`,
  `d28ez-frozen.json`, `d28ez-grades.json`,
  `d28ez-results.json`, `launch/d28ezparts.py`,
  `launch/d28ezgrid.py` and `launch/d28ezsum.py`.
  2026-12-29 Pacific.
