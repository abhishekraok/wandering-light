"""Reference solutions with int / int-list inputs, for value tracing (traced-values-dev-set #207).

    cd ~/repos/wandering-light
    RUN=checkpoints/traced-values-20261207          # holds raw/, in the main checkout
    HF_HUB_OFFLINE=1 uv run --with 'datasets>=4.0' python experiments/traced_values/sources.py $RUN
        # -> $RUN/sources.jsonl, $RUN/sources.txt

Groups:
  outside-v3       pooled MBPP / CodeARC / LeetCode solutions that are in no world-v3 split
  output-rejected  the same three datasets, problems the world loaders drop only for their output type
  kodcode          KodCode-V1, the train shards in $RUN/raw (kodcode-*.parquet)
  codeio           CodeI/O PyEdu raw, the leading byte range in $RUN/raw (codeio-raw-*.jsonl)
  world-eval, world-dev, world-fit   world-v3 eval, dev and fit solutions, traced only so carve.py
                   can leave out new tasks that repeat a value of an eval solution (both sets) or
                   of a dev solution (training), and count the ones that repeat a fit value

The pool is the earlier probe's `checkpoints/trace-probe-20261205/solutions/pool.jsonl`
(trace-library-data #204), read beside $RUN.

A row is {id, group, source, entry, solution, given}: `given` holds the inputs
the source ships (tests, asserts, invocations). Expected outputs are not kept;
tracing takes the solution's own value. Only the inputs must be in the world-v3
domain (extract.in_domain, at most three arguments).
"""

import ast
import glob
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "world_behaviours"))
import extract  # noqa: E402

RUN = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path()
POOL = RUN.parent / "trace-probe-20261205/solutions/pool.jsonl"
WORLD = ROOT / "wandering_light/evals/data/stack_pbe_world_v3"
MIN_GIVEN = 3
# Machine-written and scraped code is executed, so keep only code that cannot reach the system.
ALLOWED = {
    "math",
    "itertools",
    "collections",
    "functools",
    "heapq",
    "bisect",
    "typing",
    "operator",
    "string",
    "re",
    "copy",
    "fractions",
    "decimal",
    "statistics",
    "numbers",
    "datetime",
    "random",
}
DENIED = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "exit",
    "quit",
    "breakpoint",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
}


def safe(src):
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError):
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.Import) and any(
            a.name.split(".")[0] not in ALLOWED for a in n.names
        ):
            return False
        if (
            isinstance(n, ast.ImportFrom)
            and (n.module or "").split(".")[0] not in ALLOWED
        ):
            return False
        if isinstance(n, ast.Name) and n.id in DENIED:
            return False
        if (
            isinstance(n, ast.Attribute)
            and n.attr.startswith("__")
            and n.attr != "__init__"
        ):
            return False
    return True


def inputs_ok(given):
    """Distinct in-domain argument lists of one arity, or None."""
    if (
        not given
        or len({len(a) for a in given}) != 1
        or not 1 <= len(given[0]) <= extract.MAX_ARGS
    ):
        return None
    if not all(extract.in_domain(x) for a in given for x in a):
        return None
    if len({tuple(type(x) is int for x in a) for a in given}) != 1:
        return None  # an argument that is an int in one test and a list in another
    seen, out = set(), []
    for a in given:
        key = json.dumps(a)
        if key not in seen:
            seen.add(key)
            out.append(a)
    return out if len(out) >= MIN_GIVEN else None


def plain_args(args):
    return [extract.as_plain(a) for a in args]


def pooled(funnel):
    """The pool by world-v3 membership: outside it, or its eval, dev or fit behaviours."""
    from wandering_light import corpus_hub
    from wandering_light.stack_pbe import load

    dev = set(json.loads((WORLD / "dev_split_v1.json").read_text())["dev"])
    manifest = json.loads((WORLD / "manifest.json").read_text())
    if not all((WORLD / s["path"]).exists() for s in manifest["splits"].values()):
        corpus_hub.fetch_corpus(WORLD / "manifest.json")
    world = {
        t.behaviour: "world-eval"
        if t.split == "eval"
        else "world-dev"
        if t.behaviour in dev
        else "world-fit"
        for t in load(WORLD)
    }
    for it in map(json.loads, POOL.open()):
        group = world.get(it["id"], "outside-v3")
        funnel[group, "pooled"] += 1
        # world-v3's extended tests include lists of 13-15 elements: drop those tests, not the solution
        tests = [
            t["args"]
            for t in it["tests"]
            if all(extract.in_domain(x) for x in t["args"])
        ]
        given = inputs_ok(tests)
        if given:
            yield {
                "id": it["id"],
                "group": group,
                "source": it["source"],
                "entry": it["entry"],
                "solution": it["solution"],
                "given": given,
            }


def output_rejected(funnel):
    from datasets import load_dataset

    pooled = {json.loads(line)["id"] for line in POOL.open()}

    def emit(source, ident, entry, solution, given):
        funnel["output-rejected", f"{source} scanned"] += 1
        given = inputs_ok(given)
        if ident in pooled or not given:
            return None
        funnel["output-rejected", f"{source} in-domain inputs, not pooled"] += 1
        if not safe(solution):
            return None
        return {
            "id": ident,
            "group": "output-rejected",
            "source": source,
            "entry": entry,
            "solution": solution,
            "given": given,
        }

    for row in load_dataset(
        "google-research-datasets/mbpp", "full", split="train+test+validation+prompt"
    ):
        try:
            parsed = [extract.parse_mbpp_assert(t) for t in row["test_list"]]
        except (SyntaxError, ValueError):
            parsed = [None]
        if any(p is None for p in parsed) or len({p[0] for p in parsed}) != 1:
            # the expected value may be what fails to parse: read the call alone
            parsed = []
            for t in row["test_list"]:
                try:
                    call = ast.parse(t.strip()).body[0].test.left
                    parsed.append(
                        (call.func.id, [ast.literal_eval(a) for a in call.args], None)
                    )
                except (SyntaxError, ValueError, AttributeError, IndexError):
                    parsed = []
                    break
            if not parsed or len({p[0] for p in parsed}) != 1:
                funnel["output-rejected", "mbpp scanned"] += 1
                continue
        # MBPP ships three asserts; the challenge tests add a few more inputs
        extra = []
        for t in row.get("challenge_test_list") or []:
            try:
                call = ast.parse(t.strip()).body[0].test.left
                if call.func.id == parsed[0][0]:
                    extra.append([ast.literal_eval(a) for a in call.args])
            except (SyntaxError, ValueError, AttributeError, IndexError):
                pass
        got = emit(
            "mbpp",
            f"mbpp-{row['task_id']}",
            parsed[0][0],
            row["code"],
            [plain_args(a) for _, a, _ in parsed] + [plain_args(a) for a in extra],
        )
        if got:
            yield got

    for row in load_dataset("newfacade/LeetCodeDataset", split="train+test"):
        given = []
        try:
            for case in row["input_output"][: extract.MAX_TESTS]:
                given.append(plain_args(extract.parse_leetcode_input(case["input"])))
        except (SyntaxError, ValueError, TypeError):
            given = []
        got = emit(
            "leetcode",
            f"leetcode-{row['task_id']}",
            row["entry_point"],
            row["prompt"] + "\n" + row["completion"],
            given,
        )
        if got:
            yield got

    problems = {
        r["problem_id"]: r
        for r in load_dataset("anjiangwei/CodeARC-Problems", split="train")
        if r["type"] == "annotated"
    }
    calls = {}
    for row in load_dataset("anjiangwei/CodeARC-Invocations", split="train"):
        if row["type"] != "annotated":
            continue
        try:
            call = ast.parse(row["input"].strip()).body[0].value.args[0].right.args[0]
            calls.setdefault(row["problem_id"], []).append(
                (call.func.id, [ast.literal_eval(a) for a in call.args])
            )
        except (SyntaxError, ValueError, AttributeError, IndexError):
            calls.setdefault(row["problem_id"], []).append(None)
    for pid, row in sorted(problems.items()):
        parsed = calls.get(pid, [])
        if (
            not parsed
            or any(p is None for p in parsed)
            or len({p[0] for p in parsed}) != 1
        ):
            funnel["output-rejected", "codearc scanned"] += 1
            continue
        got = emit(
            "codearc",
            f"codearc-{pid}",
            parsed[0][0],
            row["code"],
            [plain_args(a) for _, a in parsed],
        )
        if got:
            yield got


def literal_calls(test_src, names):
    """{name: [args]} for calls of `names` in a test file whose arguments are all literals."""
    out = {}
    try:
        tree = ast.parse(test_src)
    except (SyntaxError, ValueError, RecursionError):
        return out
    for n in ast.walk(tree):
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in names
            and not n.keywords
        ):
            try:
                out.setdefault(n.func.id, []).append(
                    plain_args([ast.literal_eval(a) for a in n.args])
                )
            except (ValueError, SyntaxError, TypeError):
                out.setdefault(n.func.id, []).append(None)
    return out


def kodcode(funnel):
    import pyarrow.parquet as pq

    for path in sorted(glob.glob(str(RUN / "raw" / "kodcode-*.parquet"))):
        table = pq.read_table(
            path, columns=["question_id", "subset", "style", "solution", "test"]
        )
        for row in table.to_pylist():
            funnel["kodcode", "scanned"] += 1
            try:
                defs = {
                    n.name
                    for n in ast.parse(row["solution"]).body
                    if isinstance(n, ast.FunctionDef)
                }
            except (SyntaxError, ValueError, RecursionError):
                continue
            calls = literal_calls(row["test"], defs)
            if not calls:
                continue
            entry = max(calls, key=lambda k: sum(a is not None for a in calls[k]))
            funnel["kodcode", "tests call a top-level function"] += 1
            given = inputs_ok([a for a in calls[entry] if a is not None])
            if not given:
                continue
            funnel["kodcode", "in-domain inputs"] += 1
            if not safe(row["solution"]):
                continue
            yield {
                "id": f"kodcode-{row['question_id']}",
                "group": "kodcode",
                "source": f"kodcode:{row['subset']}",
                "entry": entry,
                "solution": row["solution"],
                "given": given,
            }


def codeio(funnel):
    (path,) = sorted((RUN / "raw").glob("codeio-raw-*.jsonl"))
    with path.open() as fh:
        for i, line in enumerate(fh):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break  # the byte range ends inside a row
            funnel["codeio", "scanned"] += 1
            try:
                fn = [
                    n
                    for n in ast.parse(row["refcode"]).body
                    if isinstance(n, ast.FunctionDef) and n.name == row["funcname"]
                ][-1]
            except (SyntaxError, ValueError, RecursionError, IndexError):
                continue
            params = [a.arg for a in fn.args.args]
            if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
                continue
            given = [
                [io["input"].get(p) for p in params]
                for io in row["ios"]
                if isinstance(io.get("input"), dict) and set(io["input"]) == set(params)
            ]
            given = inputs_ok(given)
            if not given:
                continue
            funnel["codeio", "in-domain inputs"] += 1
            if not safe(row["refcode"]):
                continue
            yield {
                "id": f"codeio-{i}",
                "group": "codeio",
                "source": "codeio",
                "entry": row["funcname"],
                "solution": row["refcode"],
                "given": given,
                "repo": (row.get("meta") or {}).get("repo_name"),
            }


def main():
    funnel, kept = Counter(), Counter()
    with (RUN / "sources.jsonl").open("w") as fh:
        for group in (pooled, output_rejected, kodcode, codeio):
            for row in group(funnel):
                kept[row["group"]] += 1
                kept[row["group"], row["source"]] += 1
                fh.write(json.dumps(row) + "\n")
    lines = [f"{n:7d}  {g}: {what}" for (g, what), n in funnel.items()]
    lines += ["", "kept (in-domain inputs, at least 3 distinct, safe to run):"]
    lines += [
        f"{n:7d}  {k if isinstance(k, str) else ' / '.join(k)}" for k, n in kept.items()
    ]
    (RUN / "sources.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
