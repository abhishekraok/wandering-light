# Can a learner recognize an old problem in new coordinates?

## Before trying changes of coordinates

Negate each input and negate the output of a minimum
procedure and it computes the maximum. Which changes
of coordinates can the machine find for itself? Can a
single discovery extend **every** program the learner
has written? In [Akyürek et al.](https://proceedings.mlr.press/v267/akyurek25a.html)
the transformations and inverses serve related purposes
at test time. Here find the transformations by search,
identify when they translate multiple familiar functions
into one another and try them on whole new procedures.
Compare [rebinding old programs](traced-program-rebinding.md)
and [predicting extra examples](traced-predicting-new-examples.md).
Keep the examples unmodified for acceptance.

### A training-only ceiling

* Probe the equal-cost machine for unary programs that
  return to the original input when followed by another
  one, in both orders. Include the identity and lift
  scalar maps to lists. Draw fresh synthetic integer and
  list questions for validation. Deduplicate by behavior.
  Keep a changed coordinate system if using it on
  **both** sides takes at least two distinct basic
  procedures into other basic procedures, including on
  new validation inputs. Require different behaviors.
  Inspect what survives. The pairs provide evidence
  on this domain, no universal proof.
* Freeze this menu. Form calls to every ordinary
  operation, the ungraded practice submissions of
  `cpr0-25000` and its final inventions. Use raw
  arguments in any order, allowing repetition. Try also
  replacing a single argument by a basic calculation on
  raw inputs. Limit to at most two arguments to manage
  expansion. Wrap the old program with the encoder and
  its inverse. Compare to unchanged programs, encoding
  only, decoding only, and mismatched pairs with the
  same menu. Keep contributions from practice separate
  from those of basic operations.
* Use only shown inputs and desired outputs on the
  training tune split. To keep this diagnostic small,
  filter candidates using a shown pair, then check
  complete matches. Freeze fits before grading, with
  up to 32 distinct programs per condition and request.
  Record truncation. Independently replay and grade
  expanded stack programs. Report the gain under perfect
  selection in this pool over the first 25k practice,
  100k deployment order, and separately how much
  comes from unanswered requests. This pays no time
  bill and assumes an impossible chooser.
* Expect signs, offsets and list order to account for
  most of the usable changes. Predict at least one
  percentage point of potential from translating practice
  functions beyond the raw ones. Stop this route to
  deployment if matched changes offer under three
  points of total potential, under one point from
  unanswered requests as a share of all requests,
  or no unique successes over the controls. A pass
  would still require paying for learning and use
  against longer search on excluded generators.

Prefix `coa`. 2026-12-27 Pacific.

## Changes of coordinates reproduce familiar answers

**No new answers on unanswered requests.** The paired
changes offered 6.19 points of possible repairs to the
original 72.16% solve rate on training tune. Even a
perfect chooser found no repair unique to the paired
changes. Stop the deployment test.

| Wrapping an existing function | Potential gain, points | On 4+, points | Raw arguments only, points | Potential unique to this route, points |
|---|---:|---:|---:|---:|
| Unchanged | 5.84 | 7.96 | 2.75 | 0.00 |
| Change inputs | 6.53 | 8.85 | 3.44 | 1.37 |
| Change output | 4.12 | 4.42 | 2.06 | 0.00 |
| Matched changes | 6.19 | 7.96 | 2.75 | 0.00 |
| Mismatched changes | 4.12 | 1.77 | 1.37 | 0.00 |
| Union | 8.59 | 9.73 | | |

* The screen learned negation, shifts and list
  reversal. It found that changing signs takes
  minimum to maximum, a shift exchanges the odd
  and even filters, and reversal takes dropping
  the first item to dropping the last. The first
  probe counted repeated **inputs** against one-to-one
  maps and rejected all scalar maps. Corrected by
  deduplicating the panel before checking any map.
  Reran discovery before making any suggestions.
* Among matched changes, wrapped basic procedures
  gave 2.06 points of potential and wrapped practice
  programs 5.15. The latter add 4.12 points of
  possible repairs beyond the former. Other controls
  still contained each of those repairs. Compare
  [choosing among fits](traced-behavioural-evidence.md)
  before trying to turn this into a policy.
* Grouped by the actual input and output transformations
  on each signature. Exhausted mismatches among
  those transformations. Allowed a separate cap per
  source and wrapping, prioritizing raw inputs. The
  screen encountered a full bucket on 52.58% of all
  requests, 41.92% for matched changes, and 0.00%
  for unanswered requests. The native screen compared
  transformed answers before full program expansion.
  Expansion rejected 1.11% of distinct checked proposals.
  The retained pool passed independent replay on
  every shown pair. These are upper bounds **within
  that pool**, with no charge for trying candidates.
* See `launch/coa.py`, `launch/coafix.py`,
  `launch/coa-src/probe.cpp`, `launch/cobank.py`,
  `launch/cotest.py`, `launch/coap.py`,
  `launch/coag.py`, `coa-coordinates.json`,
  `coa-complete.json`, `coa-check.json`,
  `coa-offers.json` and `coa-grade.json`.
  2026-12-27 Pacific.
