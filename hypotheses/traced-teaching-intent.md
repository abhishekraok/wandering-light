# Can a learner recognize the examples someone chose to teach a program?

## Before comparing a test to its neighbors

A program may produce the desired outputs by
coincidence. Would someone illustrating that
program have picked these particular examples?
[Pragmatic program synthesis](https://proceedings.neurips.cc/paper_files/paper/2020/hash/99c83c904d0d64fbef50d919a5c66a80-Abstract.html)
models a teacher choosing examples for a
listener. Try a local version in which teaching
means exposing a possible error. For instance,
a test with different arguments can reveal a
swap, while one with identical arguments cannot.

The [previous recognition test](traced-behavioural-evidence.md#would-the-solver-recognize-the-answer-again)
asked whether the action model would recognize
a program's answers on other inputs. Here
compare how many nearby **programs** the
displayed examples can rule out, relative
to nearby inputs. A program can gain support
even when every other original candidate
agrees with it on all of those inputs.

* Use the same frozen alternatives on excluded
  training sources and tune, first eight fits
  within 4,096 attempts of the first at 50k,
  with 512 as a shorter window. Retain the
  original programs and prices. Use the old
  local probes made from the displayed inputs,
  up to 16, retaining the link to the example
  each one changes. Verify the displayed
  results. Only compare inputs where the
  programs evaluated return the right type.
  Never look up any label for a new input.
* Change one action at a time. Substitute
  another input read, bypass a call with one
  of its arguments, or replace an operation
  by one of the eight highest marginal
  probability alternatives of the same input
  signature, using the original trained policy.
  Deduplicate identical token sequences.
  Recompute the whole expression, including
  subsequent calls. These alternatives to the
  candidate are potential misunderstandings.
  They never replace the answer themselves.
* Within each candidate and example, compare
  the displayed input with each of its available
  variants. Let d be the fraction of valid
  misunderstandings exposed by the original
  minus the fraction exposed by the variant,
  using the same set in both fractions. Give
  the original odds exp(4d) of being picked
  over that variant. Normalize over the
  original and variants and take the log
  probability relative to uniform. Sum over
  displayed examples, with zero when there
  is no comparison, and add to negative half
  the original search price. Keep the first
  if a replay fails. Audit how often the
  evidence separates correct and wrong.
* Compare taking the opposite sign, shifting
  evidence between candidates, using only
  reads and bypasses, only alternative calls,
  a uniform menu of substitutions and the
  fraction exposed on the original examples
  alone. Predict +0.25 percentage points on
  excluded training overall, 4+ positive,
  ahead of reversed and shifted scores and
  no loss on tune at the wider window. Check
  shorter windows and paired uncertainty.
  If it misses, ask whether the assumption
  about teaching works on independently
  generated tests with a known objective.
  No dev or locked test. Main checkout's
  `checkpoints/learning-value-20261221/`,
  prefix `d28gd`. 2026-12-29 Pacific.
