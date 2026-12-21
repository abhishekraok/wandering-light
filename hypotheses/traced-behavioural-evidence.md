# Can the solver learn when to distrust an apparent solution?

## Before measuring headroom, 2026-12-21 Pacific

**Idea.** Search can learn what to do with evidence it can acquire
for itself. An apparent solution defines a model of how outputs will
change when we intervene on inputs. On training problems, relate the
predicted response of each plausible model to its success away from
the shown examples. At inference, use what these models predict on
cheap variations to make a choice. The variations have **no known
target**. They may also violate implicit input restrictions. A good
system should rarely overrule useful solutions.

There is substantial interference from [accidental agreement](traced-counterexample-teacher.md#what-the-teacher-verifies).
A [linear selector](traced-fragment-search.md#reranking-recheck-and-timing-calibration)
barely changed accuracy and cost much more. Different searches
with [agreement features](traced-fragment-search.md#the-ceiling-on-selecting-among-four-fits)
had too little headroom on longer tasks. Reconsider this with
a single shared chart and [learned functions](traced-open-search.md#the-contribution-of-executing-learned-functions).
The question comes from [behavioral tests](https://aclanthology.org/2020.acl-main.442/)
and [metamorphic testing](https://arxiv.org/abs/2312.15302).
Here the solver must infer which behaviors are plausible from
earlier searches. No additional user, oracle or reference program
answers questions at deployment.

### Upper bound

Use training groups only. Begin with the existing mine and tune
split on traced. On mine, use the corresponding counterexample
student trained outside each source fold, with the original
`folds.json` from the [open search](traced-open-search.md).
On tune use the full corrected student. No training on tune or
on evaluation tasks. No locked test. Use the unchanged actions
and example order, delayed execution, lifts, 10% joins, 50k
attempts. Keep searching within that allowance after a forward
match, for up to 4096 extra attempts or 32 shown solutions
including the first, whichever comes first. Also look at
earlier stops by truncating these traces. Check that first
solutions, first work and all misses agree with the ordinary
solver. Use separate capped processes. Joins that supply the
only match keep that answer. Independently replay all candidates
with the standard grader to measure headroom. A missing grade is
incomplete.

**Prediction.** A perfect choice among the proposals could
add at least 4 percentage points overall on mine, including
at least 2 points on problems with four or more reference
steps. Require both and positive headroom at 4+ on tune
before fitting a selector. This is potential from *training*
labels, never the solve score of a method. Record timing of
the larger chart. Estimate how much work accrues after the
first hit and how much a more selective policy could avoid.

### A testable predictor

If there is room, learn to prefer solutions from the alternative
set. Use only shown inputs and outputs, costs and paths from
the solver, its own models, and candidate behavior on synthesized
inputs as features. Compare first fit, program-only evidence,
and a model that sees both. Include simple controls which
ignore the change in outputs or ignore the task. Start with
regularized linear preferences and a small tree ensemble if
available. Give each training problem equal weight when comparing
correct and incorrect programs. Limit the tests to an explicit
prefix of the retrieved solutions. Include replay and choice
in search time, with additional interpreter calls charged.

Screen on tune. Require one percentage point over first fit,
positive change on longer tasks and a lead over giving baseline
search enough attempts to cover inference costs. To credit the
behavioral tests require a further gain over the same fit without
those features. Use fresh confirmation on excluded sources or
a preregistered dev comparison before any claim of generalization.
Report the cost of learning, and the generalization that remains
when no known whole solution can replay the task. Do not use
untried answer grades to decide when to stop at inference.

Keep logs and pilot code under
`checkpoints/learning-value-20261221/` in the main checkout.
