# Can a durable distance store make exact action labels affordable?

**Status.** The annotation ceiling is measured. A cross-run distance store and its cold/warm comparison remained proposals.

On `wl-core-v1`, a four-integer root reached 3,566 states at depth 4 and 20,918 at depth 5. The 20k-state limit bound before the nominal depth-6 limit. Against distances established with a 2M-state cap, the frozen annotator certified 15/15, 17/17, 6/6, 2/2 and 0/1 queries at distances 1–5. In the size sweep, root labels had coverage 0.67 at d5 and zero at d6–8. A store keyed by basis would cache bounds, promote an observed length k by exhausting through k−1, and assign optimal moves only when the relevant distances are exact. The existing sweep cache was study-local. Whether reuse helps the d7–8 readout or only saves repeated work remains unmeasured.

Sources [persistent-certified-distance-store (#94)](https://github.com/abhishekraok/wandering-light/issues/94) · [size-sweep coverage](../reports/compute-optimal-20260903/README.md) · [study-local label cache](../reports/compute-optimal-20260903/oracle-labels.json.gz).
