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

## Original examples rarely look more deliberate than their neighbors

![Teaching scores on saved alternatives](../reports/learning-value-20261221/teaching-intent.png)

**The preference misses the screen.** Adding
the teaching model moved solves by +0.10
points [−0.35, +0.58] on excluded training
sources. A smaller choice window gained
0.24 points [−0.15, +0.68]. Both lost on tune.
Keep the original policy.

| Score added to the original | Solved | 4+ | Wrong | Short window | Tune |
|---|---:|---:|---:|---:|---:|
| None | 75.69% | 60.96% | 16.46% | 75.69% | 73.88% |
| Teaching preference | 75.79% | 61.10% | 16.37% | 75.94% | 73.20% |
| Teacher prefers hiding mistakes | 75.21% | 60.25% | 16.95% | 75.40% | 73.88% |
| Shift between candidates | 75.35% | 60.39% | 16.80% | 75.45% | 73.88% |
| Reads and bypasses only | 75.60% | 60.53% | 16.56% | 75.74% | 72.51% |
| Operation substitutions only | 75.65% | 61.24% | 16.51% | 75.79% | 73.54% |
| Uniform substitutions | 75.74% | 61.10% | 16.42% | 75.89% | 73.54% |
| Exposure on original inputs only | 75.89% | 61.38% | 16.27% | 75.89% | 72.51% |

* With the wider window the original examples
  exposed **0.66 points fewer** mistakes than
  their neighbors for the first correct
  candidate. The first wrong candidate exposed
  1.12 points fewer. On mixed choices where
  replay succeeded, the teaching score differed
  in 95.67% of these pairs and favored the
  correct one in 52.86% of those. On tune that
  preference was 49.18%. Using it alone gave
  70.92% solves on excluded sources.
* The adjustment changed 7.79% of programs,
  repairing 0.58% and spoiling 0.49% of
  requests. Replay verified 98.51% of
  multiple-choice requests in the bounded
  interpreter. Retained the original answer
  on the rest. Reversing the sign of the log
  adjustment after normalization gave 75.35%.
  Original-only exposure summed the exposed
  fractions times four. Intervals resample
  by source. No timing claim.
* Registration `cd1cf932`, `d28gd-frozen.json`,
  `d28gd-results.json`, `launch/d28gdgrid.py`
  and `launch/d28gdscore.py`. 2026-12-29 Pacific.

## Before letting a program choose an ambiguous demonstration

A weak signal can have two causes. Either the
examples were chosen for some other reason,
or we could not recover the intended program
even if someone were trying to teach it.
Isolate the second question.

* Use the first solution and the earliest of
  its saved alternatives that differs on a
  fresh, defined input among the same local
  probes. Require that both reproduce every
  shown answer. The demonstrations on offer
  are precisely the original example rows.
  Neither candidate can be ruled out by any
  of them. The probe served to establish that
  the programs really differ. No grade, source
  label, held-out example or probe response
  enters either player's choices. Use the
  excluded training and tune panels separately.
* In each direction in turn one program is
  the target. The teacher knows its own program
  and the menu of examples but has no rival
  program or price model. It offers the example
  that exposes the most single operation
  substitutions, uniformly over ties. Count
  only replacements executable with the right
  output type on all the displayed examples.
  When none apply all rows tie. Partition
  replacement names deterministically in half.
  Teach with all substitutions on one side.
  Repeat with sides exchanged. This tests
  teaching intent with literal fit fixed.
* A pupil sees which row was chosen and knows
  the menu and both candidates. For each,
  score the test by the fraction of plausible
  mistakes caught above the mean on that
  program. Choose the candidate with the
  higher score. Primary pupil uses the eight
  most likely replacement operations per
  action on the other side according to the
  search prior. Compare all and uniform eight
  on that side, input and bypass errors only,
  and a pupil using the teacher's own model.
  Include the exact decision with the teacher's
  tie probabilities as an upper bound.
* Report the probability of recovering the
  target with equal prior, half credit on ties,
  integrating over both teaching directions,
  both sides and every teaching tie. With
  random examples this must be 50%. Predict
  at least 55% on excluded sources with the
  independent pupil, lower paired limit above
  chance and positive transfer to tune. Credit
  the learned menu only for a positive paired
  lead over uniform. This is a communication
  test using the learner's solutions, not a
  score on the original problems. No dev or
  test. Prefix `d28ge`. 2026-12-29 Pacific.

## Some teaching intent transfers without sharing the same mistakes

![Which pupils can read a deliberate choice of example](../reports/learning-value-20261221/teaching-game.png)

**Giving the pupil all the other substitutions
worked best among the independent models.**
It inferred the target 55.15% of the time
[53.94%, 56.39%] and 53.20% on tune
[50.93%, 55.41%]. The primary learner gave
53.97% and 49.81%, missing its target. Its
lead over the uniform menu of equal size
was +1.02 points [0.10, 1.97] on excluded
sources and −3.60 [−6.21, −1.01] on tune.
Do not credit the frequency model.

| What the pupil knows | Excluded training | Tune |
|---|---:|---:|
| Random example | 50.00% | 50.00% |
| Input reads and bypasses | 51.55% | 51.84% |
| Independent uniform substitutions | 52.95% | 53.41% |
| Independent likely substitutions | 53.97% | 49.81% |
| All independent substitutions | 55.15% | 53.20% |
| Same substitutions as teacher | 62.14% | 59.89% |
| Exact probabilities of teaching each example | 68.54% | 67.55% |

* A distinguishable pair with identical
  displayed responses was available on
  26.94% of excluded requests and 27.84%
  of tune. The candidate programs implied
  different probabilities of choosing each
  example in 60.40% and 58.02% of the
  respective games. Failure on a new input
  alone never qualified a pair.
* Both programs took turns as the target.
  Calculated the expectation over all teaching
  ties and both halves of the vocabulary,
  averaging per request before resampling
  by source. Checked the random-example
  result and the optimal probability bound
  on every case. The split separates names of
  replacement operations. Distinct replacements
  can still behave identically.
* This result requires an explicit teacher and
  knowledge of which examples it could have
  picked. The original tasks provide neither.
  No added solves or deployment test. Registration
  `2ebf9050`, `d28ge-cases.json`, `d28ge-results.json`
  and `launch/d28gegrid.py`. 2026-12-29 Pacific.
