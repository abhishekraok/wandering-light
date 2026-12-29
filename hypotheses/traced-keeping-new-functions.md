# Which new computations does a learner need to keep?

## Before reconstructing a new function from earlier ones

A solved problem can teach an executable
feature. As more arrive, keep a new one only
when a short description in the old features
fails. This would separate what the machine
has to remember from the number of things it
knows how to compute. A learned procedure could
play a role in explaining the next one even if
it never appears in that procedure's code.

[Fast Function Extraction](https://trent.st/content/2011-GPTP-FFX-paper.pdf)
selects a sparse model from constructed features.
[SymReg-MT](https://ancalime.de/download/publications/Zwick2014_LMCEatECML_SymRegMT.pdf)
shares features between related regressions.
Here both the incoming feature and the old ones
are executable programs invented by search.
Compare [exact matches](traced-same-function.md),
[library diversity](traced-diverse-inventions.md)
and [fitting one output](traced-finding-an-output-transformation.md).

* Replay the 96 functions from each of the
  one-pass PCG models learned on the training
  exclusions. Use their order of estimated
  compression savings. Treat each as a new
  black box on its own typed arguments. Start
  with the original lifted operations and raw
  inputs. Only keep an incoming function as
  a new feature if the current bank cannot
  reconstruct it. Do not use discarded
  functions to predict later ones. Record
  the reference and transformation needed
  to recover each discarded one.
* Use the [generated arguments](traced-teaching-by-example.md)
  and evidence floor from the earlier
  duplicate check. Require exact agreement
  including undefined results. Compare a
  direct alias, an affine transform of one
  function and a sparse affine expression
  using up to two. Require matching shapes
  for list operations, allowing a scalar to
  broadcast beside a list. Prefer aliases,
  then single expressions, then pairs with
  cheaper coefficients. Match proportional
  remainders as in the output study. Every
  retained recipe must also run on its own
  as ordinary mark-28, under the same limits
  as the teacher.
* Primary comparison uses the same argument
  signature. Also allow binding compatible
  arguments in any order, with repetition.
  Run the latter with the original primitives
  alone to see whether previously learned
  features add anything. Try simpler functions
  first and seeded random order on the same
  libraries. Freeze before evaluating on fresh
  generated arguments and a second challenge
  with wider integers and lists. A single
  difference anywhere invalidates a replacement.
  Report insufficient fresh evidence separately.
  Cross-check successful reconstructions with
  the independent interpreter.
* Expect at least 15% of incoming functions
  to be reconstructible with 98% precision,
  at least 5 points beyond aliases and 3 points
  beyond what the original operations already
  explain. Require those gains in confirmed
  replacements before trying a new deployment
  strategy. Include the cost of the recipes
  before claiming any memory or execution
  savings. No tuning, dev or locked test.
  Prefix `d28gp` in the main checkout's
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.

## A learner can reconstruct two fifths of the incoming functions

![Generated tests of reconstruction from earlier functions](../reports/learning-value-20261221/keeping-functions.png)

**Earlier inventions explained an additional
5.90% of the incoming functions.** The original
operations and raw inputs explained 34.72%.
Together they explained 40.63%, with all proposed
replacements passing both fresh panels. The
result ranged from 37.50% to 42.71% across the
libraries. Teaching short functions first gave
40.97%, random order gave 40.28%. The stricter
same-signature test passes the screen.

* For example, the learner explained the sum
  of the odd entries as the total minus a
  **learned** sum of even entries. Elsewhere
  it predicted a quotient from the argument
  and an old remainder, and the remainder
  from the quotient in another library.
  A recovered function could not become a
  building block for the next one.
* An alias alone reached 1.74%. Allowing an
  offset and scale reached 29.51%. Allowing
  pairs as well reached 40.63%. Of all incoming
  functions, 27.78% took a single feature and
  12.85% took a pair in that last experiment.
  The active memories differ because each
  learner retains only what it failed to explain.
  98.96% had enough evidence to try.
* Reassigning arguments raised confirmed
  coverage to 47.57%, compared with 41.67%
  from fixed operations and 5.21% with
  aliases alone. Precision fell to 97.16%.
  Each error changed whether the computation
  was defined, for example by evaluating a
  quotient on a zero denominator. Wider
  random inputs caught none of these errors.
  Fresh draws in the original range caught
  all observed errors. The independent
  interpreter agreed on every accepted recipe
  including undefined results. Finite panels
  cannot establish equivalence.
* **Cost matters.** Replacing every strict
  match raised the expanded mark-28 token
  count by 38.03% on replaced functions and
  5.40% across the whole library. Only 2.78%
  of all functions got shorter. Keeping only
  those replacements would save 0.37% of all
  body tokens, with 0.00% of the functions
  both shorter and dependent on an invention.
  These are lengths of executable bodies,
  excluding metadata, discovery and any
  effect on the number or cost of calls.
* Registration `21b8a68a`. See `d28gp-frozen.json`,
  `d28gp-grades.json`, `d28gp-results.json`,
  `d28gp-sizes.json`, `launch/d28gprun.py`,
  `launch/d28gprecipes.py`, `launch/d28gpfreeze.py`,
  `launch/d28gpverify.py` and `launch/d28gpcost.py`.
  No dev or locked test. 2026-12-29 Pacific.

## Before removing predictable calls from the menu

If a new function is easy to reconstruct, can
the solver get by without that shortcut? Try
the direct intervention. Give the final fit a
chance to recover answers, as in the
[total cost comparison](traced-finding-an-output-transformation.md#learning-beats-spending-the-training-cost-on-search).

* Use the **proposals** on the first panel in
  the same-signature experiment. Remove the
  corresponding names. Keep prices on every
  remaining function exactly as before,
  including normalization over the full set.
  Leave training as it was. No substitution
  at the point of the call. In particular,
  the final fit cannot assemble an intermediate
  step on demand. This measures the need for
  instant access to the original operations.
* On the training exclusions compare with the
  full library, the same number of functions
  retained from the top of the compression
  ranking, and a shuffled decision within
  signature and thirds of that ranking. Average
  the shuffle over seeds 0 to 4. Also remove
  **all** invented operations from search and
  test the complementary set of just the
  predictable ones. Check identical model
  prices and regrade every answer.
* Run at 100k with the 10% reserve and
  `--affine`. Predict removing predictable
  functions costs at most 0.25 points, loses
  at most 0.50 on 4+, adds at most 0.25 wrong
  and beats the average shuffle and the top
  set by at least 0.25 points on solve. Report
  95% intervals paired by source. Report where
  removed names were used, what replaced them,
  and how much code they represented. Consider
  paying for selecting and refitting a smaller
  library only if this screening comparison
  passes. No timing claim, dev or locked test.
  Prefix `d28gr`. 2026-12-29 Pacific.

## Predictable functions still deserve shortcuts

![Performance after withdrawing different calls](../reports/learning-value-20261221/predictable-shortcuts.png)

**Keep the compression ranking.** Giving up
the functions the bank could reconstruct left
76.33% solved against 76.86% for full search.
That cost 0.54 points [−0.14, 1.22]. Wrong rose
0.88 points [0.20, 1.57]. Skipping these names
also cost 0.88 points [0.14, 1.63] against
keeping equally many by estimated savings.
Do not pay to reconstruct functions for pruning.

* Predictable functions accounted for 44.08%
  of learned calls in correct submissions.
  They appeared in 18.19% of correct answers
  and 11.26% of correct answers on 4+.
  Withdrawing them kept every success that
  did not use one. Where they did appear,
  90.24% remained correct. Of those original
  cases, 75.96% now used only original actions
  with no final fit, 13.24% used a retained
  invention without a fit and 1.05% used the
  fit. Another 9.41% became wrong. Losses on
  1.36% of all requests exceeded gains on 0.83%.
* Removing predictable names beat the average
  shuffle by 0.34 points [−0.14, 0.83] and
  gave 63.34% on 4+, versus 62.67% shuffled
  and 63.62% full. Keeping only predictable
  functions reached 74.38%. Removing every
  invention gave 73.89% with prices still
  trained for the full set. The top-ranked
  control reached 77.20% while retaining
  53.21% of expanded body tokens. This
  control's size was set by the number of
  reconstruction proposals. Test the effect
  of training with a larger vocabulary at
  a fixed deployment size separately.
* Confirmed identical remaining prices, exact
  reproduction of the original full results
  and independent grading. All comparisons
  on excluded training sources, with 95%
  intervals by source and equal attempt
  allowances. No timing, dev or test claim.
  Registration `11cc3c96`, `d28gr-choices.json`,
  `d28gr-frozen.json`, `d28gr-results.json`,
  `launch/d28grgrid.py`, `launch/d28grchoose.py`,
  `launch/d28grscore.py`. 2026-12-29 Pacific.
