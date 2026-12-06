# ruff: noqa: SIM115, RUF005, F841
"""Summarize raw/<lib>.jsonl from tracer.py. Usage: python analyze.py toolz more_itertools funcy"""

import collections
import json
import random
import sys
from pathlib import Path

D = Path(__file__).parent


def short(v, n=60):
    s = json.dumps(v, separators=(",", ":"))
    return s if len(s) <= n else s[: n - 3] + "..."


def plain(v):
    """Compact human rendering of ser() output."""
    if isinstance(v, dict):
        if "proxy" in v:
            return f"<#{v['proxy']}>"
        for tag in ("list", "tuple", "range"):
            if tag in v:
                inner = ",".join(plain(x) for x in v[tag]) + (
                    ",..." if "len" in v else ""
                )
                return {
                    "list": f"[{inner}]",
                    "tuple": f"({inner})",
                    "range": f"range[{inner}]",
                }[tag]
        if "str" in v:
            return repr(v["str"])
        if "callable" in v:
            return v["callable"]
        if "float" in v:
            return str(v["float"])
        return "<" + next(iter(v.values())).__str__() + ">"
    return json.dumps(v)


def render(c):
    args = [plain(a) for a in c["args"]] + [
        f"{k}={plain(v)}" for k, v in c["kwargs"].items()
    ]
    if "exc" in c:
        out = f"raises {c['exc']}"
    elif c.get("result_kind") == "iter":
        out = (
            "iter["
            + ",".join(plain(x) for x in c["yielded"])
            + (",..." if not c["exhausted"] else "")
            + "]"
        )
    else:
        out = plain(c.get("result"))
    return f"#{c['id']} {c['fn']}({', '.join(args)}) -> {out}"


def analyze(lib):
    calls, meta, tests, dropped = [], None, 0, []
    for line in open(D / "raw" / f"{lib}.jsonl"):
        r = json.loads(line)
        if r.get("meta"):
            meta = r
        elif "fn" in r:
            calls.append(r)
        elif "test_end" in r:
            tests += 1
        elif "dropped" in r:
            dropped.append(r["dropped"])
    by_key = {(c["test"], c["id"]): c for c in calls}

    def out_int(c):
        if "exc" in c:
            return False
        if c.get("result_kind") == "iter":
            return c["yield_int"]
        return c.get("result_kind") == "int"

    def arg_ok(c, allowed):
        ks = c["arg_kinds"]
        srcs = [by_key.get((c["test"], s)) for s in c["src"]]
        for k in ks:
            if k == "proxy":
                if not all(s is not None and out_int(s) for s in srcs):
                    return False
            elif k not in allowed:
                return False
        return True

    n = len(calls)
    top = [c for c in calls if c["parent"] is None]
    exercised = {c["fn"] for c in calls}
    int_only = [c for c in calls if out_int(c) and arg_ok(c, {"int"})]
    int_cb = [c for c in calls if out_int(c) and arg_ok(c, {"int", "callable"})]
    int_iter = [
        c for c in calls if out_int(c) and arg_ok(c, {"int", "callable", "iter"})
    ]
    with_cb = [c for c in calls if "callable" in c["arg_kinds"]]
    exc = sum("exc" in c for c in calls)
    iter_res = [c for c in calls if c.get("result_kind") == "iter"]
    unexhausted = sum(not c["exhausted"] for c in iter_res)
    never_pulled = sum(c["n_yielded"] == 0 and not c["exhausted"] for c in iter_res)

    # (a) dataflow chains among top-level calls within one test
    topk = {(c["test"], c["id"]) for c in top}
    parent = {k: k for k in topk}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for c in top:
        for s in c["src"]:
            if (c["test"], s) in topk:
                parent[find((c["test"], c["id"]))] = find((c["test"], s))
    if VALUE_EDGES:

        def seqval(v):
            if isinstance(v, dict):
                for tag in ("list", "tuple"):
                    if tag in v and "len" not in v and len(v[tag]) >= 2:
                        return json.dumps(v[tag])
            return None

        def resval(c):
            if "exc" in c:
                return None
            if c.get("result_kind") == "iter":
                return (
                    json.dumps(c["yielded"])
                    if c["exhausted"] and len(c["yielded"]) >= 2
                    else None
                )
            return seqval(c.get("result"))

        by_test = collections.defaultdict(list)
        for c in top:
            by_test[c["test"]].append(c)
        for cs in by_test.values():
            cs.sort(key=lambda c: c["id"])
            takers = collections.defaultdict(list)  # arg value -> calls taking it
            for b in cs:
                for x in b["args"] + list(b["kwargs"].values()):
                    sv = seqval(x)
                    if sv is not None:
                        takers[sv].append(b)
            for a in cs:
                rv = resval(a)
                if rv is None or rv in {seqval(x) for x in a["args"]}:
                    continue
                for b in takers.get(rv, []):
                    if b["id"] > a["id"]:
                        if a["id"] not in b["src"]:
                            b["src"].append(a["id"])
                        parent[find((b["test"], b["id"]))] = find((a["test"], a["id"]))
    comps = collections.defaultdict(list)
    for k in topk:
        comps[find(k)].append(by_key[k])
    int_set = {(c["test"], c["id"]) for c in int_cb}

    def expr(c, seen=()):
        kids = [by_key.get((c["test"], s)) for s in c["src"]]
        kids = [
            k
            for k in kids
            if k is not None and k["parent"] is None and k["id"] not in seen
        ]
        return (
            c["fn"]
            + "("
            + ",".join(sorted(expr(k, seen + (c["id"],)) for k in kids))
            + ")"
        )

    chain_sizes = collections.Counter()
    distinct3, distinct3_int, examples = {}, {}, []
    for members in comps.values():
        sz = len(members)
        chain_sizes[min(sz, 6)] += 1
        if sz >= 3:
            used = {s for m in members for s in m["src"]}
            sinks = [m for m in members if m["id"] not in used]
            key = ";".join(sorted(expr(m) for m in sinks))
            distinct3.setdefault(key, members)
            if all((m["test"], m["id"]) in int_set for m in members):
                distinct3_int.setdefault(key, members)

    # (b) internal call trees: roots are top-level calls with traced descendants
    children = collections.defaultdict(list)
    for c in calls:
        if c["parent"] is not None:
            children[(c["test"], c["parent"])].append(c)

    def cb_names(c):
        return {
            a["callable"]
            for a in c["args"] + list(c["kwargs"].values())
            if isinstance(a, dict) and "callable" in a
        }

    def tree_sig(c, depth=0, cbs=frozenset()):
        cbs = cbs | cb_names(c)
        kids = [k for k in children.get((c["test"], c["id"]), []) if k["fn"] not in cbs]
        if depth > 6:
            return c["fn"] + "(...)"
        sigs = sorted({tree_sig(k, depth + 1, cbs) for k in kids})
        return c["fn"] + ("(" + ",".join(sigs) + ")" if sigs else "")

    def size(c):
        return 1 + sum(size(k) for k in children.get((c["test"], c["id"]), []))

    tree_sizes = collections.Counter()
    trees3, trees3_int = {}, {}
    for c in top:
        s = size(c)
        if s > 1:
            tree_sizes[min(s, 6)] += 1
            sig = tree_sig(c)
            nodes = sig.count("(") + sig.count(",") + 1 - sig.count("()")
            if "(" not in sig:
                continue  # only callback calls below it
            fns = {
                p.strip("(),")
                for p in sig.replace("(", " ")
                .replace(")", " ")
                .replace(",", " ")
                .split()
            }
            if s >= 3 and len(fns) >= 2:
                trees3.setdefault(sig, c)
                if (c["test"], c["id"]) in int_set:
                    trees3_int.setdefault(sig, c)

    print(
        f"## {lib}: {tests} test items, {len(meta['public'])} public functions wrapped, {len(exercised)} exercised"
    )
    print(f"calls {n} (top-level {len(top)}, internal {n - len(top)}); raised {exc}")
    print(
        f"int-only in+out {len(int_only)} ({len(int_only) / n:.0%}); +callable args {len(int_cb)} ({len(int_cb) / n:.0%}); "
        f"+opaque iterator args {len(int_iter)} ({len(int_iter) / n:.0%})"
    )
    print(
        f"distinct fns with any int-only call: strict {len({c['fn'] for c in int_only})}, "
        f"allowing callable args {len({c['fn'] for c in int_cb})}"
    )
    print(
        f"calls past the per-test cap, not recorded: {sum(dropped)} in {len(dropped)} tests"
    )

    # A component is a connected group; a directed chain needs each call's
    # result to reach the next. Every maximal result-to-argument path:
    def paths(key):
        c = by_key[key]
        feeds = [(c["test"], s) for s in c["src"] if (c["test"], s) in topk]
        feeds = [k for k in dict.fromkeys(feeds) if k != key]  # combine(x, x): one edge
        if not feeds:
            return [(c["fn"],)]
        return [(*p, c["fn"]) for k in feeds for p in paths(k)]

    fed = {(c["test"], s) for c in top for s in c["src"]}
    ends = [
        p
        for c in top
        if (c["test"], c["id"]) not in fed
        for p in paths((c["test"], c["id"]))
    ]
    by_length = collections.Counter(min(len(p), 6) for p in ends)
    directed3 = sorted({p for p in ends if len(p) >= 3})
    print(
        "(a') maximal directed chains among top-level calls, length 1/2/3/4/5/6+: "
        f"{[by_length[i] for i in range(1, 7)]}; distinct of 3+: {len(directed3)}"
    )
    print(
        "     (identity links: a call that returns its own argument makes a "
        "false link to the next call given that object)"
    )
    for p in directed3:
        print("     ", " -> ".join(p))
    print(
        f"callable arg {len(with_cb)} ({len(with_cb) / n:.0%}); iterator results {len(iter_res)}, not exhausted {unexhausted}, never pulled {never_pulled}"
    )
    print(
        f"(a) dataflow components among top-level calls, size 1/2/3/4/5/6+: {[chain_sizes[i] for i in range(1, 7)]}"
    )
    print(
        f"    distinct components of 3+ calls {len(distinct3)}, of which all-int(+callable) {len(distinct3_int)}"
    )
    print(
        f"(b) internal trees (top-level calls with traced descendants) size 2/3/4/5/6+: {[tree_sizes[i] for i in range(2, 7)]}"
    )
    print(
        f"    distinct 3+ trees, >=2 distinct fns, callbacks excluded: {len(trees3)}; root call int-only(+callable): {len(trees3_int)}"
    )
    for sig in list(trees3)[:SHOW]:
        print("     ", sig[:150])
    return distinct3, distinct3_int


VALUE_EDGES = "--value-edges" in sys.argv
SHOW = 40 if "--all-trees" in sys.argv else 6
sys.argv = [a for a in sys.argv if not a.startswith("--")]

if __name__ == "__main__":
    random.seed(0)
    allc = {}
    for lib in sys.argv[1:]:
        d3, d3i = analyze(lib)
        allc[lib] = (d3, d3i)
    print("\n## sample components of 3+ calls (int-only preferred)")
    for lib, (d3, d3i) in allc.items():
        pool = list(d3i.items()) or list(d3.items())
        for key, members in random.sample(pool, min(4, len(pool))):
            print(f"[{lib}] {key}   ({members[0]['test'].split('::')[-1]})")
            for m in sorted(members, key=lambda m: m["id"]):
                print("    " + render(m)[:200])
