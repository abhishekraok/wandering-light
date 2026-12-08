# Do long random walks produce useful tasks beyond the BFS horizon?

**Conclusion.** On TypedList, walks revisited short-distance scalar regions. On the stack, they got far from the root through diffuse stack growth. Distance and unique endpoints failed to establish useful tasks on either substrate.

For `wl-core-v1`, 300 walks of length 40 collapsed to 43–56 distinct endpoints per root. At length 80, 99% were within distance 6 (mode 2). Under the same uniform legal, non-identity successor rule on four stack roots, each of 300 executable-26 walks had a distinct endpoint at lengths 40 and 80. Only 1%/0% remained within the depth-5 ball, and median stack depth was 15.5/29.5. Unguarded mark-28 likewise gave 300 distinct endpoints, grew to about depth 40 at length 80, and left 54–58% with a captured symbol on top. Guarding both body and closure kept 300 endpoints but reduced median depth at length 80 to 12.0–13.5 and symbol-top share to ≤1%, with 76–78% list-top. Distances beyond 5 were not certified. Separate solver runs showed directed search can pass the shallow exhaustive frontier.

Sources [walk experiment and per-root output](../reports/walk-collapse-stack-20260908/) · [TypedList experiment driver](../experiments/walk_collapse.py) · [follow-up on the step-by-step solver](https://github.com/abhishekraok/wandering-light/issues/55).
