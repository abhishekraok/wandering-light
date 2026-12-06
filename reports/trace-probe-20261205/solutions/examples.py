# ruff: noqa: SIM115
"""Print example pipelines and non-pipelines (world-v3 joined) with their entry source."""

import ast
import json
import random

pool = {json.loads(l)["id"]: json.loads(l) for l in open("pool.jsonl")}
rows = [json.loads(l) for l in open("per_solution.jsonl") if json.loads(l)["world"]]
rng = random.Random(0)


def src(r):
    it = pool[r["id"]]
    name = it["entry"].rsplit(".", 1)[-1].strip("()")
    tree = ast.parse(it["solution"])
    fn = [
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name
    ][-1]
    if (
        fn.body
        and isinstance(fn.body[0], ast.Expr)
        and isinstance(fn.body[0].value, ast.Constant)
    ):
        fn.body = fn.body[1:] or [ast.Pass()]
    return ast.unparse(fn.body) if len(fn.body) > 0 else ""


for shape, lo, hi in (("pipeline", 4, 9), ("other", 6, 14)):
    cand = [r for r in rows if r["shape"] == shape and lo <= r["L"] <= hi]
    rng.shuffle(cand)
    seen = set()
    for r in cand:
        tag = (r["source"], tuple(r["reasons"][:1]))
        if tag in seen:
            continue
        seen.add(tag)
        print(
            f"--- {r['id']} {shape} reasons={r['reasons']} L={r['L']} macro={r['world'][1]} mark28={r['world'][0]}"
        )
        print(src(r)[:400])
