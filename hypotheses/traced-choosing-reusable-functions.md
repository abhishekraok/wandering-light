# Which functions pay for their place in a language?

## Before measuring marginal reuse, 2026-12-25 Pacific

The [current library](traced-open-search.md) rewards repeated
code. A function can also save work where **nobody has written
its body**. For example a long computation on lists may only
need to work on sorted nonempty lists at one call site. Another
function may do the same job there. Conversely, two apparently
excellent functions may compete for the same uses. Can a
learner tell what it still needs after each invention?

[Stitch](https://arxiv.org/abs/2211.16605) optimizes compression
after rewriting programs. [ReGAL](https://proceedings.mlr.press/v235/stengel-eskin24a.html)
studies generalization by refactoring, and
[decompiling a search policy](https://proceedings.mlr.press/v235/palmarini24a.html)
uses a learner to help choose abstractions. Here test whether
we can share calls by **executing** them on values from other
solutions. Make the comparison against a strong syntax-only
procedure that accounts for overlapping rewrites.

1. Use only the verified corrected student's mining archive.
   Expand the local vocabulary. Every repeated expression, a
   subtree with one or two arguments, and a subexpression that
   uses an argument twice can provide a candidate. Keep only
   calls saving at least one tree node at a training site. Start
   with the original functions and candidates used in at least
   two requests, and measure the rest separately. Compare the
   original induction set with using the complete solved archive.
   Keep the fit data and label weight fixed for comparisons.
2. For a call site collect its argument values and expected
   result from executing that solution. First check that the
   reconstructed tree works. Compare alternatives with the
   same argument and output types on all the shown executions.
   Require variation in each argument and result. Exclude a
   result that simply copies an argument. Probe argument swaps
   too. Record failures, undefined results and cases where the
   other function had no syntactic support in the request.
   For candidate substitutions that agree, check fresh
   executions on inputs from other mining requests when
   possible. Preserve the actual values at the site by
   re-executing its input subtrees on each panel. No equality
   guarantee follows. Check the entire rewritten program on
   the original training question before fitting any change.
3. For a fixed library, rewrite each tree by a shortest-path
   dynamic program. Require exact syntax for the first test.
   Add the behavioral alternatives in a separate test. To add
   a function greedily, recompute the savings it still offers
   given the existing library, over all its sites. Charge the
   definition once. Compare to the current independent savings
   estimate, frequency, a randomized library and optimizing
   node savings without the definition cost for a common
   library size. Measure how often functions become unused.
   A further objective uses estimated search cost on the
   expanded programs instead of node count. The ranking
   model must come exclusively from mining solutions.
4. Measure coding on excluded groups in the archived training
   paths. Split by original generating program. Count savings
   outside the groups supplying each new function, with root
   uses and internal uses separate. The earlier mining
   searches share a teacher across these groups so this
   is diagnostic only. Predict that choosing functions by
   marginal value will compress new solutions better. Predict
   that substitution by execution loses many apparent matches
   on other inputs. Carry it forward only if it adds a valid
   new encoding to at least 2% of solutions and still saves
   at least 0.5% of nodes compared to the same syntax-only
   procedure. Report the cost of finding these matches.
5. For a promising objective freeze the original library size
   and half that size. Also allow stopping at zero marginal
   gain. First compare to the original labels and reinduction
   from the same archive with the existing independent scores.
   Use the same regularized prices, total word weight and
   delayed cached learner at 10k and 50k on tune with 10%
   handwritten joins. A useful result gains a percentage
   point overall with a gain at 4+ steps at one cap and no
   loss above half a point at the other. Alternatively save
   10% solver CPU, gaining on both whole-job clocks with no
   loss. Include mining, induction, fitting, verification and
   deployment. Compare to giving the cheaper method 25%, 50%
   or 100% more attempts, doubling further to first cover
   both clocks. Rebuild without each held-out source fold
   for confirmation and require positive paired evidence
   by source, including gains on long problems, before any
   separate dev registration. Keep the locked test closed.

Private evidence in `checkpoints/learning-value-20261221/`
in the main checkout.
