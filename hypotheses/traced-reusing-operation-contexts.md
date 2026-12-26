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
