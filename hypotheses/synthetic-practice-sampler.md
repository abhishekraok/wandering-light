# Does changing the synthetic practice sampler help the solver solve world tasks?

**Proposed.** Compare changes to the hand-written sampler against continuing with the same sampler at the same training budget. The original proposal also compares random edits, a competence-based curriculum and agent-proposed edits. Its multi-round search has not run.

The December baseline used the same solver search settings on 258 world-v3 development behaviours. With the existing sampler one seed went from 6 solves after three cycles to 9 after six. All nine had reference programs of at most eight operations. This is a baseline for the question, with no change of sampler tested.

A smaller proposed comparison follows from the grammar. The sampler generates segments ending in a quoted body and a combinator (e.g. `[ dup mul ] map`). Only 2/258 dev reference programs have its single-segment shape. Of the 21 shortest reference programs (up to eight operations), 17 are straight-line chains (e.g. `dup mul`). These counts describe reference solutions; other programs can solve the same tasks.

**Unrun follow-up.** First score seven saved solver checkpoints to estimate the baseline learning curve and final-seed variation. Then compare the current sampler with plain chains, integer starts, both changes, and longer goals. The draft calls for equal training budgets, paired per-task gains and losses, a same-seed control repeat, and confirmation of a gain on two further seeds. It scores 247 dev tasks with the 11 single-macro tasks reported separately. The original 44 world-v3 test tasks are reserved.

[Sampler](../experiments/novelty_reduction/programs.py) · [Measured dev baselines](../reports/world-dev-split-20261206/README.md) · [test-precocial-style-sampler (#187)](https://github.com/abhishekraok/wandering-light/issues/187)
