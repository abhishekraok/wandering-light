# Can the learner find a small set of answers that predicts all the others?

## Before choosing the programs to run from a table of demonstrations

[GO-MTL](https://arxiv.org/abs/1206.6417) and
[ELLA](https://proceedings.mlr.press/v28/ruvolo13.html)
learn a sparse shared basis for related tasks.
Here the basis must consist of programs we can
actually run. We observe many black boxes on
common arguments. On the next input we want
**every** answer. Which calls are needed?
A relationship like `q(x) × k + r(x) = x`
lets us skip either a quotient or a remainder.
More interestingly, a recovered answer can
help to reconstruct others.

* Take every profitable function from each
  one-pass learner on excluded training sources,
  including the long tail beyond the usual menu.
  Check the ordinary prefix. Only the input
  coordinates are free. Even simple library
  operations must be called if needed. No
  inspection of the functions, use counts or
  execution times by the learner. Break ties
  in supplied order and also try a shuffled
  presentation. Each argument signature shares
  one panel from the [reconstruction experiment](traced-keeping-new-functions.md).
* Infer every exact match or affine relationship
  with at most two other columns on that panel.
  Predict lists only at matching lengths, allowing
  a scalar beside a list. Include all failures.
  Compare aliases, single features, a bank using
  only earlier direct calls, and allowing earlier
  reconstructed answers too. Also try closing
  all available rules before paying for the next
  column, then choosing the call whose inclusion
  unlocks the most answers. Always compute a
  complete plan before seeing fresh results.
* Test every answer on fresh generated arguments,
  wider integers and lists, and a panel emphasizing
  small integers, ties and empty lists. Run
  arithmetic exactly, abstaining and paying for an
  original call when the recipe cannot be evaluated.
  Count an inferred failure where a teacher supplies
  a value, or the reverse, as a disagreement.
  Require all answers of a predicted function to
  match for credit, and report whole-table
  reliability. Recheck disagreements with independent
  bounded execution. Report original calls spared,
  unconfirmed shortcuts, direct dependencies and
  depth. Original calls here are equally priced.
* Expect to reconstruct at least 25% of the
  functions at 98% precision or better and cover
  5 points beyond single features. Predict another
  2 points over the bank restricted to earlier
  direct calls. Require at least those coverage
  gains before trying to amortize learning,
  execution and composition costs. This diagnostic
  tests sharing opaque functions. It makes no
  claim about search time. Training only, no
  dev or locked test. Prefix `d28gu` in
  `checkpoints/learning-value-20261221/`.
  2026-12-29 Pacific.
