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
