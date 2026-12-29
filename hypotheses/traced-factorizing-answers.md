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
