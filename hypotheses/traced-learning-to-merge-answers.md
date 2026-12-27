# Can results computed in isolation teach a learner to combine them?

## Before learning on chunks, 2026-12-27 Pacific

Suppose we have the answer for each half of a list.
When is that enough to compute the answer for the
whole? If the learner can discover how to combine
two earlier answers, it can reuse work when the
**middle** of an input changes. An
[update that only appends a new item](traced-learning-updates.md)
cannot do that on its own.

[AutoLifter](https://arxiv.org/abs/2202.12193)
asks how to synthesize components for divide and
conquer. [Finger trees](https://www.cs.ox.ac.uk/ralf.hinze/publications/FingerTrees.pdf)
illustrate how an associative summary can support
operations on sequences. Here the learner chooses
which summaries it can maintain by asking prior
programs for examples. No program inspection. Test
only nonempty lists. We have checks on observations
and no guarantee of associativity elsewhere.

* Use the same distinct varying scalar behaviors,
  representatives and ungraded practice source
  as [the earlier study](traced-learning-updates.md#different-answers-can-use-the-same-update).
  Query each one on every nonempty interval of
  each practice stream. Require at least eight
  streams defined throughout. For every split,
  use the left and right answers as inputs and
  the whole answer as label. Detect contradictory
  pairs, ignoring either argument and direct
  implementations by one primitive or a read.
* Learn a binary program by example. Compare a
  direct 25k search for each eligible routine
  with counting the calls that worked using the
  same 2k, 7k, 25k cumulative schedule as for
  single-item updates. Compare both to direct
  primitive matches. Test on independent streams
  of length eight as before, then length 16 with
  items from −50 to 50. Try every parenthesization
  by checking the rule on every split of every
  interval on complete streams. By induction, if
  these checks hold then every tree built from
  the actual singleton answers gives the same
  result on this panel. Require eight complete
  streams per panel, flag insufficient coverage.
  Compare with earlier success on appends.
* Count success over the original varying scalar
  behaviors, including the ones lacking enough
  complete training data or rejecting the premise.
  I expect 10% or more to have an empirical merge
  using both operands, with at least 3% beyond
  single primitives. If that holds, check whether
  cached results help in a sequence of edits.
  Also check what fraction of
  [readouts from other summaries](traced-learning-updates.md#changing-what-the-learner-remembers)
  can be maintained by combining summaries.
  This is an execution task from functions
  supplied by prior search. No tuning or solve
  claims on dev. Prefix `umx` under
  `checkpoints/learning-value-20261221/`.

## The two halves can be easier to combine than the raw items

**The sum of even numbers has a simple rule for
combining answers. Add them.** The previous
learner had failed to find a one-item update for
this procedure, which has to handle the parity
of the next item. Another pair of routines
return the length or sum modulo three. The new
learner found the same rule for both. Add the
two results and reduce modulo three.

| Learner | Practice fit | Both fresh panels | Use both arguments | Also beyond one operation |
|---|---:|---:|---:|---:|
| One operation or a read | 31.45% | 31.45% | 29.03% | — |
| Direct search | 37.10% | 36.29% | 33.87% | 4.84% |
| Count successful operations | 42.74% | 41.94% | 39.52% | 10.48% |

All columns use the same original varying scalar
functions. The last two require passing both new
panels. 96.77% had enough complete practice
streams. For 48.39% of all functions, at least
one pair of answers had two different required
outputs. Among the earlier [readouts from
other summaries](traced-learning-updates.md#changing-what-the-learner-remembers)
that passed the wider check with primitive updates,
95.45% had valid merge rules for **every** summary
they used. This only checks that those summaries
can be maintained, without checking the readouts
on this new domain.

The earlier append experiment with counting reached
26.61% on these functions. It learned with different
examples, included list routines in its action counts
and had different tests. No matched comparison yet.
The only loss from a practice fit to new panels
in the count arm was from zero complete streams
on the wide test. See `launch/umx.py`,
`umx-results.json`, `umx-study.log`.
2026-12-27 Pacific.

### Before comparing two ways to present a new item

Use exactly the same practice prefixes in each
lesson, keeping the function selection fixed at the
original varying integer computations. Compare the
raw next item with **the original computation applied
to the singleton containing that item**. Hold the
previous state fixed as the answer to date. For
training, each eligible teacher has to work on
enough complete streams including all required
singletons in both conditions. Check contradictions
after choosing the second input. Teach on the scalar
lessons alone with the usual limits, once by direct
search and once by counting earlier calls. Include
the earlier fully trained chunk rules as a separate
comparison. Use new length eight and length 16
streams with ranges ±6 and ±50. Check free rollout
using the learned answer as state. Score on complete
reference streams, recording singleton failures as
failures even if the prefix itself is computable.
Require at least eight complete streams per panel.

I expect the prior computation to help with the
singleton. Look for a gain of five points in
confirmed routines overall for both kinds of
learner. Count the cases lost too. This comparison
measures learnability. Extra execution of a
teacher is not free. Prefix `umy`.

### Before editing the middle of a sequence

* Rediscover the counting learner's merge programs
  using the prior ungraded search as the sole input.
  Keep all validated merges that used both arguments.
  Charge the whole discovery and validation cost,
  including trying unsuccessful functions. Verify
  the roster and programs against the first study.
* Start with lists of length 16. Return every
  selected answer, then replace one random item
  and return every new answer. Use 64 edits per
  sequence. Values start and change uniformly
  over −50 to 50. Update the same position across
  a batch of 64 independent lists for each edit.
  This models an edit to a column. The replacement
  values are independent. Compare the original
  routines to prefix caching and to a balanced
  binary tree of answers. Both cached alternatives
  evaluate the original on singletons, retain
  unchanged results, and call the learned binary
  programs after each edit. Rebuild the affected
  suffix for prefix caching. Rebuild just the
  affected ancestors in the tree. Initialize all
  caches inside the bill. Apply the same native
  [graph executor](traced-learning-updates.md#what-happens-when-the-execution-engine-sees-the-computation)
  throughout. Check every reported answer,
  require agreement on all defined outputs,
  report coverage and independently replay the
  first batch in Python.
* After a pilot batch, estimate break-even on
  CPU and elapsed from the slower crossover.
  If both clocks favor the tree in use, take
  the next power of two above twice that estimate
  capped at 256 batches. Use fresh streams with
  three rotating process orders. I expect 10%
  savings including discovery over the originals
  and 5% in service over the prefix cache on both
  clocks. Check the effective reuse level and
  whether the workload demands repeated edits.
  This would give evidence of a new computational
  use for solutions discovered in search. The
  benchmark solver itself is unchanged. Prefix
  `umz`. 2026-12-27 Pacific.

### Applying the old procedure to one new item improves learning

**Keeping the previous result fixed, replace the new
item x with the answer on [x].** This increases
confirmed recovery from 25.00% to 42.74% for the
counting learner. None of its previous successes
were lost. The simpler learner gains 18.55 points
too. No extra examples or attempts per lesson.

| How the new item is represented | Direct | Count calls | Count and require both inputs |
|---|---:|---:|---:|
| The item itself | 22.58% | 25.00% | 13.71% |
| The program's answer on the singleton | 41.13% | 42.74% | 30.65% |

The frequency of contradictions was unchanged at
48.39%. The learner could often express the step
more easily after the transformation. For summing
the even terms it just adds the answer on the new
item. The earlier chunk rules reached 41.94% when
used the same way. They gained 17.74 points and lost
0.81 relative to counting with the raw item.

These are the original varying scalar behaviors.
The agreement requirement covers all complete
reference streams with a minimum coverage check.
No teacher failed on a required singleton in the
tested proposals. Additional calls to run the
original program on singletons are a real cost.
This is a test of what the learner can express, with
no speed claim. See `launch/umy.py`, `umy-compare.log`
and `umy-results.json`. 2026-12-27 Pacific.

### Before taking these questions to another language

If a representation is doing useful work, can the
same learner discover how to update **a function
in another language**? The earlier
[typed searches](search-learning-across-machines.md)
supply Python procedures. The learner will still
express its rules on the stack machine. No names,
reference solutions or teacher code for the learner.

* Take all submitted chains from the 1024 limit
  in both discovery streams and all three orders in
  `ut`. Include each prefix returning an integer
  from a list, tuple, string or bytes. Use the
  original executor. Leave out operations that hash
  the input. Require results representable by the
  same signed integers as before. Group by observed
  practice behavior within numeric sequences (lists
  and tuples) and text (strings and bytes). Keep
  varying, consistently evaluable behaviors, using
  the same minimum complete streams as before.
  Separate results on numeric sequences and text.
* Use comparable ±6 and ±50 inputs for lists
  and tuples. Use random upper and lower case
  letters, spaces, digits and punctuation for
  text, encoded identically as ASCII bytes when
  applicable. Compare representing the new item by
  its integer or character code with representing
  it by the Python procedure on that singleton.
  Use the same append lessons, limits and two
  fresh panels. Look for a five point gain with
  counting and check the direct learner too.
* Separately check arbitrary chunks. Compare the
  already discovered, validated stack combiners in
  order of frequency, a direct primitive or read,
  their union preferring the primitive, and learning
  the merge from the typed examples by counting.
  Choose on practice alone and test every split
  of every interval on both new panels. Ask for
  five additional points beyond a primitive to
  attribute a gain to previously learned programs.
  Separate earlier behavior on the same numeric
  streams from genuinely different behavior when
  possible. These are visible discovery trajectories
  only. Prefix `umr`. 2026-12-27 Pacific.
