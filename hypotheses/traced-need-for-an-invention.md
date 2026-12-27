# When does a correct answer really need a learned function?

## Before withdrawing one function at a time

A [group of larger inventions](traced-inventing-small-functions.md#a-learner-builds-an-integer-mean-and-uses-it-on-a-new-question)
helped on its own. The [dev replay](traced-practice-horizon.md#the-longer-search-gains-beyond-direct-reuse-on-dev)
also found gains on requests that needed more
than direct recall. But a program can call a
learned function that search could easily rebuild.
How often is calling one actually necessary at a
given budget? I expect most individual calls can
be replaced. Losing access should still cost more
for a used function than a comparable unused one.

* Start from the [public solver](traced-refining-examples.md#the-public-command-also-pays-for-125k)
  on all excluded training groups, repeated for
  every practice order. It learned from ungraded
  practice at 25k, then used 125k proposals on each
  new request. Freeze its knowledge, including the
  exact rounded price of every other action for
  that request. Keep the search budget, inverse
  rules, optimizer and ordering fixed. Confirm
  original program, attempts and grades by replay.
* For each distinct learned function in the chosen
  answer, remove **only that function** from the
  deployment menu and solve again. Compare with
  removal of an unused learned function with the
  same argument signature and nearest price, then
  closest primitive count, practice frequency and
  name. Exclude unmatched comparisons and report
  coverage. Also try 25% more attempts after each
  matched removal. This is a stress test of
  replaceability, with extra compute explicitly
  allowed. No changes to earlier learning or
  other operations that might contain the same
  subexpression.
* First measure correctness lost per distinct
  used function in an originally correct answer.
  Include missing and wrong replacements. Use a
  paired 95% bootstrap by generating program across
  all orders. Require positive lower bound for
  excess loss over matched deletion. Report both
  budgets and what happens on originally incorrect
  answers. Separately report the share of **all**
  requests originally solved for which removing at
  least one used invention individually loses the
  solve, including the contribution on longer
  requests. Stratify by whether the original answer
  used one invocation on original inputs only,
  or composed calls with other operations.
* Conditioning on the winner makes this a
  diagnostic. It cannot directly identify the
  global effect of removing a function before
  search, or how much a replacement learner
  could recover. If most calls prove replaceable,
  ask if practice alone can predict which ones
  to keep. No dev or test. Records under
  `checkpoints/learning-value-20261221/`, prefix
  `nei`. 2026-12-27 Pacific.
