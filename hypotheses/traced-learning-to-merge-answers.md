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
