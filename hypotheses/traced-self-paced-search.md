# Can an agent learn more by choosing when to return to a problem?

## Prediction, 2026-12-21 Pacific

**Solve the cheap problems first. Learn from them before
paying for long searches.** A randomly ordered
[stream](traced-stream-learning.md) finishes hard problems
before the learner has seen many examples. If a batch of
requests is available together, the agent can discover
which ones are easy and use their answers to improve how
it solves the rest. This tests whether a curriculum helps
the computation that generates the data. [Self-paced
learning](https://papers.nips.cc/paper/2010/hash/e57c6b956a6521b28495f2886ca0977a-Abstract.html)
increases the difficulty of training examples. [Levin tree
search with context models](https://arxiv.org/abs/2305.16945)
learns from problems solved with increasing budgets. Here
every answer counts, training uses no grades, and the same
per-problem attempt ceiling applies to the entire sequence.
The earlier [bootstrap](traced-fast-bootstrap.md) charged
a separate set of training problems to the evaluation.

1. Use the same shuffled **training** groups as in the online
   experiment. Try a short pass on every pending request. An
   answer is final on its first submission, even if wrong.
   Retry only tasks without a program. Charge every attempt,
   including joins, restarts and repeated work, against that
   task's 50k limit. Hold timing boundaries and worker count
   fixed. The objective is solve rate and total cost over
   the batch, not fast first response on a live stream.
2. Train only from previously submitted answers whose whole
   source group has finished. No task or related variant still
   waiting for a solution can appear in the fit. Use only the
   shown examples and the submitted operations, no hidden
   feedback. Start with the standard table and compare to
   uniform prices on every non-read word. Fit the ordinary
   price model, with and without function discovery before the
   final pass, and try fixed-size moments if competitive.
   No new operations before the final pass. Use the same
   positions, verification, grouping and charging conventions
   throughout. Record a digest at each fit and audit the
   chronology and total work per task.
3. Try initial limits of 256, 1k and 4k followed by the
   remaining effort. Also try 512 then 4k, or 1k then 10k
   and the remainder. Include fixed search with the same
   restarts to isolate the change in order from learning.
   Compare fresh runs with the normal first-encounter stream
   and ordinary fixed 50k, then 75k or 100k to cover total
   CPU and elapsed if needed. Check reversed scheduling order
   and repeat shuffled seeds where the reading depends on
   variation. The restart comparison needs the same total
   attempt cap per task. If needed, include intermediate
   total caps for matched compute.
4. Seek 1 point more than shuffled learning from the same
   starting prices at no greater total cost or at least 15%
   less total CPU at no lower accuracy and no higher elapsed.
   Require positive 4+ and a positive paired interval by
   source to claim a solve improvement. Inspect the fraction
   of answers that fail grading, and whether a schedule
   affects transfer to new groups. Compare to simple restart
   and one-pass search even if no schedule beats the stream.
   Check any promising recipe on tune and then on excluded
   groups, with fresh fits inside each fold. No use of dev
   as a pool for learning or for model selection. Evidence
   under `checkpoints/traced-open-20261220/` in the main
   checkout.
