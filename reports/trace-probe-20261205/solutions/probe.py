# ruff: noqa: PLW1510, B905, B007
"""Shape of in-domain reference solutions in a library-call basis (trace-library-data #204).

cd ~/repos/wandering-light
D=checkpoints/trace-probe-20261205/solutions
HF_HUB_OFFLINE=1 uv run --with 'datasets>=4.0' python $D/probe.py pool    # -> pool.jsonl
uv run python $D/probe.py run          # -> results.jsonl (2 workers, resumable)
uv run python $D/probe.py summary      # -> summary.json + printed tables
"""

import json
import statistics as st
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
POOL, RESULTS = HERE / "pool.jsonl", HERE / "results.jsonl"
WORLD_DIRS = [  # world-v3 probe dirs (manifest config.probe) plus the first probe
    "world-behaviours-probe-20260909",
    "world-behaviours-library-20260910",
    "world-authoring-20260910",
    "world-authoring-20260911-w2",
    "world-authoring-20260911-w3",
    "world-authoring-20260911-w4",
    "world-authoring-20260911-w5",
]


def pool():
    import random

    sys.path.insert(0, str(ROOT / "experiments" / "world_behaviours"))
    import extract

    rng = random.Random(17)
    items = {}
    for loader in (
        lambda: extract.mbpp_candidates(rng),
        lambda: extract.codearc_candidates(rng),
        lambda: extract.leetcode_candidates(rng, ("Easy", "Medium", "Hard")),
    ):
        for it in loader():
            it["origin"] = "loader"
            items[it["id"]] = it
    # authored behaviours carry the extended test sets world-v3 was built from
    for d in WORLD_DIRS:
        for line in (ROOT / "reports" / d / "behaviours.jsonl").open():
            it = json.loads(line)
            prev = items.get(it["id"], {})
            it["origin"] = "authored"
            it.setdefault("difficulty", prev.get("difficulty"))
            items[it["id"]] = it
    with POOL.open("w") as fh:
        for it in sorted(items.values(), key=lambda r: r["id"]):
            fh.write(
                json.dumps(
                    {
                        k: it.get(k)
                        for k in (
                            "id",
                            "source",
                            "origin",
                            "difficulty",
                            "entry",
                            "solution",
                            "tests",
                        )
                    }
                )
                + "\n"
            )
    print(Counter((r["source"], r["origin"]) for r in items.values()))


def run_one(item):
    job = json.dumps(
        {"src": item["solution"], "entry": item["entry"], "tests": item["tests"]}
    )
    try:
        p = subprocess.run(
            [sys.executable, "-I", str(HERE / "trace_child.py")],
            input=job,
            capture_output=True,
            text=True,
            timeout=180,
            cwd=HERE,
        )
        out = (
            json.loads(p.stdout.strip().splitlines()[-1])
            if p.stdout.strip()
            else {"ok": False, "error": f"crash:{p.returncode}:{p.stderr[-200:]}"}
        )
    except subprocess.TimeoutExpired:
        out = {"ok": False, "error": "timeout"}
    except json.JSONDecodeError:
        out = {"ok": False, "error": "bad-json"}
    out.update(
        id=item["id"],
        source=item["source"],
        origin=item["origin"],
        difficulty=item.get("difficulty"),
    )
    return out


def run():
    done = {json.loads(l)["id"] for l in RESULTS.open()} if RESULTS.exists() else set()
    todo = [json.loads(l) for l in POOL.open()]
    todo = [t for t in todo if t["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to run", flush=True)
    with RESULTS.open("a") as fh, ThreadPoolExecutor(2) as ex:
        for i, out in enumerate(ex.map(run_one, todo)):
            fh.write(json.dumps(out) + "\n")
            fh.flush()
            if i % 100 == 0:
                print(i, out["id"], out.get("shape"), out.get("error"), flush=True)


def length(s):
    f = s["static"]
    ops = (
        f["binop"]
        + f["unop"]
        + f["compare"]
        + f["boolop"]
        + f["subscript"]
        + f["ifexp"]
    )
    control = f["for"] + f["while"] + f["if"]
    comp = f["comp"] + f["comp_if"]
    named = f["lib_calls"] + f["method_calls"] + f["other_calls"]
    L = named + f["user_calls"] + ops + control + comp + f["augassign"]
    return {"named": named, "L": L, "L_leaves": L + f["leaves"]}


def med(xs):
    return st.median(xs) if xs else None


def q(xs):
    if not xs:
        return "n=0"
    xs = sorted(xs)
    return f"n={len(xs)} p25={xs[len(xs) // 4]} med={st.median(xs)} p75={xs[3 * len(xs) // 4]}"


def spearman(a, b):
    def ranks(x):
        order = sorted(range(len(x)), key=lambda i: x[i])
        r = [0.0] * len(x)
        i = 0
        while i < len(x):
            j = i
            while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    ra, rb = ranks(a), ranks(b)
    ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return (
        num / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5
    )


def summary():
    from wandering_light.corpus_hub import fetch_corpus
    from wandering_light.stack_pbe import load

    world, evalset = {}, set()
    for t in load(
        fetch_corpus(
            ROOT / "wandering_light/evals/data/stack_pbe_world_v3/manifest.json"
        )
    ):
        world.setdefault(t.behaviour, (len(t.program), len(t.macro_program.split())))
        if t.split == "eval":
            evalset.add(t.behaviour)
    rows = [json.loads(l) for l in RESULTS.open()]
    ok = [r for r in rows if r.get("ok") and r["errors"] == 0]
    print(
        f"pool {len(rows)}; executable on all tests {len(ok)}; "
        f"all pass {sum(r['passed'] == r['n_tests'] for r in ok)}"
    )
    print(
        "not executable:",
        Counter(
            (r.get("error") or "test-errors").split(":")[0]
            for r in rows
            if not (r.get("ok") and r["errors"] == 0)
        ),
    )
    for r in ok:
        r.update(length(r))
        ex = r["executed"]
        r["exec_L"] = med([a for a, _ in ex]) if ex and not r["censored"] else None
        r["exec_named"] = med([b for _, b in ex]) if ex and not r["censored"] else None
    out = {}
    print("\n== shape by source (executable) ==")
    for src in ("mbpp", "codearc", "leetcode", "all"):
        rs = [r for r in ok if src in ("all", r["source"])]
        c = Counter(r["shape"] for r in rs)
        n = len(rs)
        if not n:
            continue
        feats = {
            k: sum(
                1
                for r in rs
                if (
                    r["static"][k]
                    if k != "loop"
                    else r["static"]["for"] + r["static"]["while"]
                )
            )
            / n
            for k in (
                "loop",
                "if",
                "ifexp",
                "comp",
                "lambda",
                "recursive",
                "mutator_calls",
                "augassign",
                "reassigned",
            )
        }
        print(
            src,
            n,
            {k: f"{v / n:.0%}" for k, v in c.items()},
            {k: f"{v:.0%}" for k, v in feats.items()},
        )
        print("  static named", q([r["named"] for r in rs]))
        print("  static L    ", q([r["L"] for r in rs]))
        print("  static L+lv ", q([r["L_leaves"] for r in rs]))
        print(
            "  exec named  ",
            q([r["exec_named"] for r in rs if r["exec_named"] is not None]),
        )
        print(
            "  exec L      ",
            q([r["exec_L"] for r in rs if r["exec_L"] is not None]),
            "censored",
            sum(1 for r in rs if r["censored"]),
        )
        for shape in ("pipeline", "pipeline+cond", "other"):
            ss = [r for r in rs if r["shape"] == shape]
            print(f"    {shape:14s} L {q([r['L'] for r in ss])}")
        out[src] = dict(c)
    # leetcode by difficulty
    for d in ("easy", "medium", "hard"):
        rs = [
            r
            for r in ok
            if r["source"] == "leetcode" and (r.get("difficulty") or "").lower() == d
        ]
        if rs:
            c = Counter(r["shape"] for r in rs)
            print(
                "leetcode",
                d,
                len(rs),
                {k: f"{v / len(rs):.0%}" for k, v in c.items()},
                "L",
                q([r["L"] for r in rs]),
            )
    print("\n== world-v3 join ==")
    wj = [r for r in ok if r["id"] in world]
    print(
        f"world-v3 behaviours {len(world)}; with executable reference {len(wj)}; missing",
        sorted(set(world) - {r["id"] for r in wj})[:20],
    )
    for src in ("mbpp", "codearc", "leetcode", "all", "eval44"):
        rs = [
            r
            for r in wj
            if src in ("all", r["source"]) or (src == "eval44" and r["id"] in evalset)
        ]
        c = Counter(r["shape"] for r in rs)
        print(
            f"{src:8s} n={len(rs)} named {med([r['named'] for r in rs])} L {med([r['L'] for r in rs])} "
            f"L+leaves {med([r['L_leaves'] for r in rs])} execL {med([r['exec_L'] for r in rs if r['exec_L'] is not None])} "
            f"execNamed {med([r['exec_named'] for r in rs if r['exec_named'] is not None])} "
            f"macro {med([world[r['id']][1] for r in rs])} mark28 {med([world[r['id']][0] for r in rs])} "
            f"pipe {c['pipeline'] / max(1, len(rs)):.0%} pipe+cond {c['pipeline+cond'] / max(1, len(rs)):.0%}"
        )
        for shape in ("pipeline", "pipeline+cond", "other"):
            ss = [r for r in rs if r["shape"] == shape]
            if ss:
                print(
                    f"   {shape:14s} n={len(ss)} L {med([r['L'] for r in ss])} macro "
                    f"{med([world[r['id']][1] for r in ss])} mark28 {med([world[r['id']][0] for r in ss])}"
                )
    rat = [world[r["id"]][1] / max(1, r["L"]) for r in wj]
    rat2 = [world[r["id"]][0] / max(1, r["L"]) for r in wj]
    print(f"ratio macro/L median {med(rat):.2f}; mark28/L median {med(rat2):.2f}")
    print(
        f"world medians all 566: macro {med([v[1] for v in world.values()])} mark28 {med([v[0] for v in world.values()])}"
    )
    ev = [world[b] for b in evalset]
    print(
        f"world medians eval {len(ev)}: macro {med([v[1] for v in ev])} mark28 {med([v[0] for v in ev])}"
    )
    rs_i = [(world[r["id"]][1], r["L"], world[r["id"]][0]) for r in wj]
    if len(rs_i) > 2:
        print(
            f"spearman L~macro {spearman([a for a, _, _ in rs_i], [b for _, b, _ in rs_i]):.2f} "
            f"L~mark28 {spearman([c for _, _, c in rs_i], [b for _, b, _ in rs_i]):.2f}"
        )
    print("\n== callables (static call sites, executable pool) ==")
    cnt = Counter(lab for r in ok for lab in r["callables"])
    total = sum(cnt.values())
    acc, k90 = 0, None
    for i, (lab, n) in enumerate(cnt.most_common(), 1):
        acc += n
        if k90 is None and acc >= 0.9 * total:
            k90 = i
    print(
        f"call sites {total}; distinct {len(cnt)}; distinct covering 90% {k90}; unresolved methods "
        f"{sum(n for l, n in cnt.items() if l.startswith('?'))}"
    )
    print(cnt.most_common(30))
    opn = sum(
        r["static"]["binop"]
        + r["static"]["unop"]
        + r["static"]["compare"]
        + r["static"]["boolop"]
        + r["static"]["subscript"]
        for r in ok
    )
    print(f"operator/subscript sites {opn} vs named call sites {total}")
    with (HERE / "per_solution.jsonl").open("w") as fh:
        for r in ok:
            fh.write(
                json.dumps(
                    {
                        k: r[k]
                        for k in (
                            "id",
                            "source",
                            "difficulty",
                            "shape",
                            "reasons",
                            "named",
                            "L",
                            "L_leaves",
                            "exec_L",
                            "exec_named",
                            "callables",
                        )
                    }
                    | {"world": world.get(r["id"])}
                )
                + "\n"
            )


if __name__ == "__main__":
    {"pool": pool, "run": run, "summary": summary}[sys.argv[1]]()
