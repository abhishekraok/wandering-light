# Can invented functions be taught without sending code?

## Before trying to reconstruct an invention, 2026-12-26 Pacific

**Can search itself translate knowledge between learners?**
After solving a problem, a learner can show how one
of its inventions behaves on inputs it makes up.
Another learner can treat the demonstrations as a new
programming problem. Does a useful skill survive this
step? Does the receiver learn a different implementation?
This concerns functions invented from earlier searches,
not the [recovery of predefined actions](traced-recovering-operations.md).

[Iterated learning](https://pmc.ncbi.nlm.nih.gov/articles/PMC2504810/)
suggests that the means of transmission can change
which structures survive. Use a single handoff first.
Compare sending a set of demonstrations to giving the
pupil an opportunity to ask for a [counterexample](https://people.csail.mit.edu/asolar/papers/Solar-LezamaTBSS06.pdf).
Both learners have the same starting operations and
the same semantics of values. The recipient does not
see the definitions to reconstruct, the practice
questions that taught them, or which operations they
used. Their order and argument signatures are public.

* Use the [ungraded 25k learner that defers inventions](traced-practice-horizon.md#the-functions-pay-off-when-solving-new-problems).
  Start from order zero in each training fold. It
  exports a ranked library. Generate operands by
  [exploring the machine](traced-learning-without-requests.md),
  using only initial operations. Try small values
  first. Keep separate instruction and assessment
  inputs. Evaluate the same definition on both,
  including failures. No evaluation requests are
  needed to generate examples.
* **Teaching.** For each signature draw up to 256
  distinct argument tuples from the instruction pool.
  Require at least eight successes and two distinct
  results. Start with one demonstration and one with
  a different result. For a static lesson give up to
  12 successful examples in all. For an interactive
  lesson show only the first two. The teacher tests
  the proposed program on its full teaching panel.
  On disagreement where the target succeeds, return
  the first such pair and repeat, up to 12 examples.
  For both methods admit only programs matching every
  successful teaching pair. Record disagreements
  on failures separately. Include a static control
  giving the same number of examples as interaction,
  determined after it ends.
* **Pupil.** Use the base stack expression search,
  equal initial prices, no inventions, no inverse rules
  or task statistics. Generate the first matching body
  only. Charge up to 25k total attempts per invention
  across retries. The proposed body is a new function
  of the declared arguments. Skip malformed, unsupported
  or ungraded attempts explicitly. Replay a separate
  assessment panel from a new exploration seed,
  removing overlaps with the instruction panel. Check
  successful matches and failures with the independent
  interpreter. Finite agreement never proves universal
  equivalence.
* **Decision.** Measure agreement on new successful
  inputs and separately on the entire domain sampled.
  Report coverage of calls in correct archived solutions
  on the corresponding excluded training groups. Count a
  function as recovered only when it passed teaching and
  matches every successful fresh example with the same
  minimum support and variation. Include unchanged
  syntax and effort. For live testing require recovery
  of functions accounting for 70% of those calls and
  at least 95% of admitted definitions with adequate
  assessment to agree there. Prefer an interactive
  lesson if it qualifies and needs fewer demonstrations
  than static with at most five points lower coverage.
* **Next comparison if successful.** Admit on teaching
  data alone. Compare search with the original, recovered
  or absent definitions. Hold the rest of the policy
  fixed to isolate the mechanism. Separately derive
  prices without the source learner's function weights.
  Include both teaching and discovery time against a
  cheaper solver given more search before claiming a
  solve advantage. Register before deployment. No dev
  or locked test. Prefix `xfn` in
  `checkpoints/learning-value-20261221/`.

## First teaching run stopped during independent replay

The searches and the teacher's checks finished. Replaying
a teacher on the larger Python whole-program fuel limit
timed out inside a fold while hashing the operands to
a nested quotation. There are no scores for that run.
See `launch/xfn.py` and `xfn-teaching.log`.

Repeat the same comparison with the Python interpreter
checking a **single call**, the unit actually offered
to the pupil. Apply the native call budget of 2048
and stop at the native bounds on integers, list length,
nesting and expanded size. This is an additional
check on the meaning of a callable operation. It
does not change the eventual grading of submissions.
Keep the process memory and wall limits. Record
disagreements including rejections. Prefix `xfr`.

## The Python check counted unfinished quotation tokens as values

The bounded repeat finished, but the replay adapter
was too strict. Some **identical** teacher and pupil
bodies returning the same answer failed its check.
Replaying the first such disagreement per affected
teacher in the first fold showed that the adapter
applied the evaluation stack height while Python was
still reading a quotation. The ordinary grader accepted
the replay. The native [word interpreter](../experiments/learned_words/vm.hpp)
packs a well-formed quotation into one value before
execution. See `launch/xfr.py`, `xfr-diagnostic.json`,
`xfr-teaching.log`, `launch/xfrdbg.py`, `xfr-debug.log`
and `xfr-trace.json`. Discard those recovery scores.

Repeat unchanged with the height bound checked
after closing the quotation, keeping the other
limits. Check the actual full-program interpreter
independently on each successful native assessment
pair as well. Require the same decisions on the
lessons and the same outcomes from native evaluation.
Use only the corrected checks for the original
decision. Prefix `xfs`.
