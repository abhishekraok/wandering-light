# Can a solver prepare for its first request by playing with the machine?

## Before generating a practice stream

What can a solver learn **before seeing any user
request**? The machine can supply both the starting
state and the question. Start with literal actions,
discover small values by trying operations and draw
input stacks from those values. Search forward with
equal prices and no attainable goal. Every distinct
nonconstant output is a possible question, with a
witness to how it arose. Can the pattern of change
in a future request tell us which of these procedures
to try?

This combines the [program generation idea in DeepCoder](https://arxiv.org/abs/1611.01989)
with [relabeling experience](https://arxiv.org/abs/1707.01495).
The [earlier relabeling test](traced-learning-from-discarded-work.md)
started from real inputs with a teacher already
fitted to requests. [Direct demonstrations](traced-first-prices.md#similarity-predicts-useful-operations-on-both-machines)
matched each action separately. [Rebuilding hidden
operations](traced-learning-prices-without-requests.md)
did poorly as a source of fixed prices. Try learning
from computations of several steps generated together.

* Generate inputs with the same exploratory play used
  for [backward search](traced-learning-without-requests.md).
  Use the small-value limit, joint draws from the
  generated types, arities one to three, and eight
  input stacks per exercise. Vary the arguments. Do
  not sample a teacher solution, a real input or any
  grades. Use uniform costs, the lifted base library
  and forward enumeration. Use the earlier private
  reservoir to keep at most 32 different outputs per
  search at 10k attempts. Start with 128 searches
  at seed zero. Check the execution of each witness
  independently. Keep the costs of collecting the
  examples and fitting, with independent audit separate.
* Estimate conditional prices by the same streaming
  statistics as for real tasks. Compare the
  [anonymous relations](traced-relational-transfer.md)
  and the standard representation. Compare keeping
  estimated frequencies versus starting all operations
  equally likely. As controls use frequencies alone
  and permute the witnesses within each starting
  panel, preserving the type and input distribution.
  Include the simpler prior from one demonstration
  per action with anonymous relations at strength four,
  uniform search with the same discovered backward
  operations and the existing handcrafted solver.
  No additional search at deployment to fit the policy.
* Screen at 10k and 50k on training tune only.
  Primary, predict that anonymous relations with the
  generated frequencies gain two points over uniform,
  one point over permuting and one point over direct
  demonstrations at 10k. Check 4+ and wrong answers.
  Take the simplest arm meeting these contrasts with
  positive change at 50k and 4+ over uniform and
  permuting to additional independent generators.
  Prefer anonymous relations and estimated frequencies
  on a tie. If gains do not survive, look at which
  practice problems were actually generated before
  considering a change.
* For an efficiency claim require a win over the
  strongest cheaper control when increasing its
  search until it covers CPU and elapsed including
  play. Check unseen training sources before dev.
  Do not use the locked test. Prefix `ipt` in
  `checkpoints/learning-value-20261221/` in the
  main checkout. 2026-12-27 Pacific.

## The search generated shallow exercises

**Stop the original approach.** On training tune
the anonymous policy tied uniform at 10k and lost
4.12 points at 50k. It beat permuting on short
search and lost on long search. No variant beat
uniform at either limit. All synthetic witnesses
passed replay, every output varied, and none was
truncated. Good examples of what the machine can
do need not be examples of what people ask it to do.

| Initial prices | Solved at 10k | 4+ | Wrong | Solved at 50k | 4+ | Wrong |
|---|---:|---:|---:|---:|---:|---:|
| Handcrafted | 60.48% | 38.94% | 16.84% | 66.67% | 49.56% | 18.90% |
| Uniform | 56.70% | 39.82% | 16.15% | 62.54% | 48.67% | 21.65% |
| Direct demonstration | 53.61% | 37.17% | 20.62% | 60.14% | 46.02% | 25.09% |
| Generated frequencies | 56.01% | 37.17% | 17.87% | 60.82% | 40.71% | 23.02% |
| Anonymous | 56.70% | 38.05% | 20.62% | 58.42% | 39.82% | 26.12% |
| Same, permuted | 55.33% | 37.17% | 18.90% | 59.45% | 41.59% | 24.40% |
| Anonymous, equal priors | 54.98% | 38.05% | 20.62% | 59.79% | 45.13% | 27.49% |
| Standard features | 53.26% | 33.63% | 22.68% | 58.76% | 42.48% | 27.84% |
| Standard, equal priors | 55.67% | 37.17% | 20.96% | 61.17% | 46.90% | 27.15% |

Only 25.99% of exercises used more than one operation,
excluding input reads. **None** used more than two.
All of the compositions were on single-argument
inputs. On requests with two inputs, just 19.79% of
programs even read both. With three inputs none used
all of them. Thus this attempt barely tested the
intended composition effect.

The combined generator and fit of the screening
models used 9.91 CPU seconds and 5.98 elapsed.
The direct demonstrator used 0.49 and 0.53. There
is no efficiency claim. See `launch/iptlearn.py`,
`launch/iptverify.py`, `launch/iptgrid.py`,
`ipt0.json`, `ipt0-audit.json`, `ipd0.json`,
`ipt-tune.json` and `cold-search.log`.
2026-12-27 Pacific.

### Before composing goals deliberately

Make it possible for play to progress past the first
frontier. Use exactly the same starting panels. Start
each short walk at one input. Keep its current result
as an argument to the next computation. Prefer a call
that combines it with a previously unused input until
all inputs have been used. Allow unary calls, old
inputs and literal partners thereafter. Limit retries
and keep only valid, nonconstant intermediate outputs
that are new in the walk. Record distinct goals once
per panel, with a witness using all starting inputs.
Ask for lengths from one through six in turn, with a
minimum sufficient to read the inputs. Do not supply
any programs for the real requests. Check the complete
witness on the displayed data.

* Keep the previous uniform, demonstration and
  handcrafted comparisons. Fit the same learned
  arms, within-panel permutation and frequency
  controls at seed zero. Also try the final action
  alone instead of all calls on the path, since a
  goal may signal the last step better than the
  entire history. Inspect lengths, novelty under
  input intervention, solve rates and errors.
* Require at least 25% of generated goals to use
  three or more calls, excluding reads. For a
  success require the same solve margins as the
  previous screen. Prefer learning the entire
  path if the final label makes less than half
  a point of difference. Check that the gain
  survives paying for the stream before trying
  more generators. If it fails, do not spend time
  on alternative sampling weights. Prefix `ipw`,
  2026-12-27 Pacific.

## Longer imaginary problems did not improve the first solver

**Stop here.** On training tune the best solve rate
at 10k was 56.70%, tying uniform prices. On 50k
the highest was 63.57%, using just action frequencies.
Conditional learning gave at most 62.89%. The
handcrafted solver remained ahead at both budgets.
Each walk read all starting inputs. Changing the
order of examples in each input column separately
produced at least one different valid answer for
every column on 82.52% of the walks. Every witness
replayed on the original examples. We succeeded in
making the synthetic lessons deeper, but 69.19%
using at least three calls and 62.84% using at
least three transformations did not translate into
better search.

| Prices | 10k | 50k | 4+ at 50k | Wrong at 50k |
|---|---:|---:|---:|---:|
| Uniform | 56.70% | 62.54% | 48.67% | 21.65% |
| Action frequencies | 56.01% | 63.57% | 46.02% | 21.65% |
| Anonymous | 56.01% | 61.17% | 45.13% | 27.49% |
| Anonymous, permuted | 56.70% | 62.89% | 47.79% | 21.65% |
| Anonymous, last action | 53.26% | 58.08% | 43.36% | 28.18% |
| Standard | 56.70% | 61.51% | 46.90% | 26.46% |
| Standard, permuted | 55.33% | 62.89% | 47.79% | 23.37% |
| Standard, last action | 50.17% | 57.73% | 46.90% | 27.84% |

Combined generation and fitting took 20.08 CPU seconds
and 11.20 elapsed. The failure at equal search limits
already misses the screen. No further seeds or dev.
See `launch/ipwlearn.py`, `launch/ipwverify.py`,
`launch/ipwgrid.py`, `ipw0.json`, `ipw0-audit.json`,
`make-multistep-goals.log` and `ipw-tune.json`.
2026-12-27 Pacific.
