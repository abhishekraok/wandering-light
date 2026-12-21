# Does learning a tree grammar beat learning word prices?

## Registration, 2026-12-20 Pacific

The [word policy](traced-fragment-search.md) learns which operations
occur in programs found by search. It gives every read of the input
the same cost and ignores the role a fragment plays in its parent.
I predict that learning a few structural preferences from those same
trees improves search on new problems, especially on longer programs.

Use the shown I/O and the same verified, non-tuning mining trajectories
that trained `clean-p2.npz`. As in [DeepCoder](https://arxiv.org/abs/1611.01989),
predict program properties to prioritize enumerative search. Use
[PHOG](https://proceedings.mlr.press/v48/bielik16.html) as motivation
for trying small contexts. No reference code, source metadata, grader
calls or information from other evaluation tasks during solving.

1. **Reads as grammar productions.** Fit the choice of a word or a
   read with the same features, regularizer and log-linear model.
   Compare one output vocabulary with a grammar conditioned on whether
   a node should produce a list or an integer. Use the parent operand
   type or goal type to supervise each occurrence. Choose among
   compatible input positions uniformly. For polymorphic words use the
   more common training type and report the approximation. Try half
   and full weight relative to the original prices. Check the value
   of predicting the read rate vs a fixed rate and of pricing the
   choice of input position.
2. **Parent context.** Count how often a particular operation or a
   read is used in each operand slot. Pool symmetric slots. Shrink
   toward overall child frequencies. Favor edges seen more than their
   base rate, clipping the adjustment to avoid excluding new
   compositions. Try 1 and 2 cost units per nat, shrinkage of 8
   pseudo-observations, and an occurrence-only alternative. Compare
   to shuffling contexts across compatible slots and to the
   unmodified policy at the same budget. Check an implementation with
   all adjustments zero. Account for the time and memory of ordering
   combinations.
3. **Learned functions.** If either approach wins on the base library
   and works better than [reusing functions](traced-open-search.md)
   alone, also train it on the compressed trees.

The first trial needs no change to the search. Let a read with
output type t cost r(t). Give each word of output type t an adjustment
of 3 − r(t), plus r(a) − 3 for each argument type a. The adjustments
cancel along internal edges, leaving only a fixed root offset and
the desired price on read leaves. Rounding and clipping to [3,24]
apply after combining terms. The enumerator still charges three
units for a literal read.

Measure on traced train only, using the same nonoverlapping
mine/tune groups. Give the new method and all controls the [delayed
solver](traced-open-search.md#both-operands-on-tune), lifted words,
10% joins, and a shared 20 ms clock with at most 50k attempts. Also
use 10k and, for promising variants, 50k without a clock. Test the
cheap read calibration before paying for context indexing. Apart
from learning, controls use the identical solver and terminal checks.

Screen for +1.5 points on the equally weighted supported bands at
20 ms or 10k over the original learned prices, with no loss on the
average of 4–5 and 6–8. Alternatively require 15% savings on solver
CPU and wall with no score loss. Compare to the nearest cheaper
control with enough extra work to cover both solve costs. Recheck
20 ms winners against interleaved same-policy repeats. Confirm on
mining groups excluded from fitting or a held-out source before
attributing a gain. Freeze any dev comparison before running it.
All new output under `checkpoints/traced-open-20261220/` in the
main checkout, including the pilot source under `launch/`.
