# Can a solved operation be used inside an unfamiliar computation?

## Before substituting functions, 2026-12-25 Pacific

[Learning functions](traced-open-search.md) compresses recurring
subtrees. [Rebinding](traced-program-rebinding.md) changes what
they run on. Another form of reuse is to change the operation
inside a larger computation. If the machine knows how to apply
two different functions to every element, it might also know
how to do this with a newly learned function. Test if shared
program structure is enough to discover where a function goes.
This draws on [LambdaBeam](https://arxiv.org/abs/2306.02049),
[AbstractBeam](https://arxiv.org/abs/2405.17514) and
[learning higher-order abstractions](https://www.ijcai.org/proceedings/2024/379).

* Start with the fixed operations and the corrected student's
  functions. Find a recurring context by leaving out the full
  body of a shorter operation inside a longer one. Require at
  least two distinct observed fillings of the hole with the
  same argument signature and the same outer argument types.
  The hole can occur inside a quotation. Use stack-effect and
  quotation checks to restrict accidental matches. No names,
  task-specific templates, test cases or hidden descriptions.
  Fill the holes with primitive or learned operations of the
  appropriate type. Skip already available bodies. Preserve
  the original expanded code for verification.
* First screen **direct calls** on tune. Bind to compatible
  inputs in different positions. Use the same ordinary VM for
  every call. Screen by the shortest shown pair, then check
  every returned program on all shown and grading examples.
  Compare the existing operations with the enlarged library.
  Measure potential new solves outside the original 10k and
  50k corrected student. Attribute coverage separately to a
  learned filler and to a learned context. Try both the existing
  library and a larger bank of rarely used functions from prior
  training solutions. Report coverage separate from cost and
  actual selection. Predict at least one point of net headroom
  overall at a cap and two on 4+ references. Do not treat
  agreement on shown examples as a verified solve.
* If the screen passes, try a small menu of substitutions
  inside ordinary search or a prefix debited from the same
  allowance. Rank by support in training solutions, predicted
  usefulness of constituent operations or retrieval from similar
  training tasks. Include a matched random choice, new primitive
  combinations alone and no substitutions. Require at least
  one point at either 10k or 50k with improving 4+ and at most
  half a point lost at the other. Verify a gain over controls
  at the first budget with covered CPU and elapsed, including
  preparation, search and verification. Fit entirely inside
  source folds, and require positive paired 95% intervals before
  dev. No tuning on dev or access to the locked test.

Private pilots and evidence under
`checkpoints/learning-value-20261221/` in the main checkout.

## Direct coverage and risk

The simple substitution procedure found correct new answers on
2.75% of tune requests. Only 0.88% on 4+ references. A larger
set of fillers from the [rare function archive](traced-retrieving-rare-functions.md)
brought the potential to 4.47% overall and 3.54% on 4+.
These are opportunities over the same corrected student at
10k or 50k. We screened on the shortest example, checked the
remaining ones and independently graded expanded programs.
A match here says nothing yet about choosing the right program.

| Direct call on an original input | New solves possible | 4+ |
|---|---:|---:|
| Existing library | 1.72% | 0.88% |
| Existing and rare functions | 3.78% | 4.42% |
| Substitutions with the larger bank | 4.47% | 3.54% |
| Substitutions beyond the existing and rare functions | 1.72% | 0.88% |

Most of the potential comes from replacing an operation in
ordinary code. Only 0.34% of tune gains have a successful
replacement **inside** a quotation. Of all requests, only
0.34% have potential and no original solution on the shown
pairs. On 13.06%, a wrong new fit could displace a correct
answer. A fallback that only handles misses has little room.

For the live test, use the fixed support, predicted logits
of the parent and filler, their similarity to training cases,
and an analogy score that subtracts the displaced operation's
logit. Try menus of 16 and 64 with cost 9 or 13. Price 9
was the prior rare function setting. Rank by maximum over
grounded contexts or by the mean. At width 16 nearest retrieval
could add 0.34% as a direct replacement, against 0.34% at risk.
Width 64 with the analogy score covers 1.03% with 0.34% at
risk. A first match from that menu loses 0.34 points in
isolation. Test these settings **within** search where the
substitution can also be a step in a longer computation.
Include fixed, random, permuted and primitive controls.

See `launch/{contexts.py,ctxdata.py,ctxcoverage.py,ctxrank.py,contextrun.py}`,
`coa-{0,1}.json`, `cob{0,1}.json` and `coc.json`. The larger
bank is `coa-1`. These are diagnostic coverage tests only.
The smaller screen ran on separate logical CPUs during other
checks. No timing claim.

## Transfer inside search, 2026-12-25 Pacific

**None of the retrieved contexts improved overall accuracy
at both caps.** The nearest-example rule with width 16 and
price 13 ties the original on tune, at 71.48% and 73.88%.
It raises the 4+ rates from 59.29% to 60.18% and from
64.60% to 65.49%. Solver CPU rises 27.9% at 10k and 11.4%
at 50k. The width 64 analogy rule with price 13 reaches
70.79% and 73.54%. At width 16 and price 9, ranking by
support gives 69.76% and 73.20%, permuted near retrieval
69.76% and 72.51%, random 70.45% and 72.85% and restricting
to primitive contexts 69.76% and 73.54%. Drop this method.
A grounded substitution that works somewhere is of little use
if its position in search displaces a better operation.

The first run stopped during setup. The retrieval code expected
a preparation method after the index was already built. The
adapter now acknowledges the call. No results from that attempt
enter the comparison. Repeated from scratch with independent
replay. See `cod10-near-16-9-all.log`, `launch/context-live-coe.sh`,
`launch/contextrun.py`, `coe{10,50}-proof.json` and
`audit-coe{10,50}.json`.
