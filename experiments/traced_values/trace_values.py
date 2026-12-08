"""Trace every solution in sources.jsonl and keep the intermediate values that have a checked reference.

    cd ~/repos/wandering-light
    RUN=checkpoints/traced-values-20261207
    uv run --with sortedcontainers python experiments/traced_values/trace_values.py $RUN [group ...]
        # -> $RUN/graded-<group>.jsonl, $RUN/traced-<group>.jsonl
    WL_RESUME=1 keeps what an interrupted run wrote; WL_LIMIT=N traces a sample; WL_WORKERS sets the pool.
    ... trace_values.py $RUN --regrade   # recount steps in the graded files after a change to steps()

The solutions are downloaded code. Each runs in a child under bubblewrap: no
network, a read-only filesystem, and no home directory beyond this Python, its
packages and these scripts (not the checkout, whose runs and drafts stay
hidden). Without a working bwrap the tracer stops, unless WL_UNSANDBOXED=1, and
then every summary row says `"sandbox": "none"`. Some LeetCode solutions import
sortedcontainers, hence --with.

Per solution: its given inputs plus inputs drawn the way world-v3 extends tests
(extract.mutate under extract.infer_invariants), run under trace_child.py until
40 calls return. A value becomes a task (the function's arguments -> the value)
if it is in the world-v3 domain on every evaluation, has at least 10 examples,
is not an argument, and takes at least 3 distinct values with none over half
the examples; one task per distinct value vector of a solution.

A task is graded when its expression, with the solution's single-assignment
top-level locals inlined, depends on the arguments alone and reproduces every
recorded value. `steps` counts the distinct applications in that expression
(calls, operators, subscripts, comprehension clauses; see steps()): the
reference's count, so an upper bound on the shortest program. Of several
expressions with one value vector only the one with the fewest steps before
inlining is graded, so a vector is lost when that one does not close. Ungraded tasks are counted, not
written. Calls are cut off by a one-second alarm, so a slow solution's tasks
can differ between runs; carve.py's manifest pins what was built.
"""

import ast
import builtins
import copy
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "world_behaviours"))
sys.path.insert(0, str(HERE))
import extract  # noqa: E402
from carve import rename  # noqa: E402

GROUPS = [
    "outside-v3",
    "output-rejected",
    "kodcode",
    "codeio",
    "world-eval",
    "world-dev",
    "world-fit",
]

SEED, WANT, MIN_EXAMPLES = 17, 40, 10
WORKERS = int(os.environ.get("WL_WORKERS", "12"))
APP = (
    ast.Call,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.Subscript,
    ast.IfExp,
)
COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
VERIFY = r"""
import json, resource, signal, sys
resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
def stop(*_): raise TimeoutError
signal.signal(signal.SIGALRM, stop)
out = []
SLOW = (TimeoutError, MemoryError, RecursionError)
for job in json.load(sys.stdin):
    # lenient: skip examples too slow to run; a match needs 3 that agree and none that differ
    lenient, agreed = job.get("lenient"), 0
    try:
        code = compile(job["expr"], "<expr>", "eval")
        good = True
        for ex in job["examples"]:
            try:
                signal.alarm(1)
                r = eval(code, {f"a{i}": a for i, a in enumerate(json.loads(json.dumps(ex["args"])))})
                signal.alarm(0)
            except SLOW:
                signal.alarm(0)
                if not lenient:
                    raise
                continue
            r = list(r) if isinstance(r, tuple) else r
            if isinstance(r, bool) or r != ex["out"]:
                good = False
                break
            agreed += 1
        if good and lenient and agreed < 3:
            good = None  # undecided
    except SLOW:
        signal.alarm(0)
        good = None  # undecided
    except BaseException:
        signal.alarm(0)
        good = False
    out.append(good)
print(json.dumps(out))
"""


def exposed(paths):
    """What makes each path open under its own name: directories to bind, and links on the way."""
    dirs, links, todo = set(), {}, [Path(p) for p in paths]
    while todo:
        p = todo.pop()
        for part in [*reversed(p.parents), p]:
            if (
                part.is_symlink()
            ):  # recreate the link alone, then follow where it points
                links[str(part)] = os.readlink(part)
                target = part.parent / os.readlink(part) / p.relative_to(part)
                todo.append(Path(os.path.normpath(target)))
                break
        else:
            dirs.add(str(p if p.is_dir() else p.parent))
    return dirs, links


def under(path, dirs):
    return any(path == d or path.startswith(d + "/") for d in dirs)


SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/etc")


def sandbox():
    """A bubblewrap prefix: no network, and of the files only the system's, Python's and HERE, read-only."""
    bwrap = shutil.which("bwrap")
    if not bwrap:
        return []
    # Python, its packages (not other path entries, such as the checkout an editable
    # install adds) and these scripts
    need = {sys.executable, sys.prefix, sys.base_prefix, sys.exec_prefix, str(HERE)}
    need |= {
        p
        for p in sys.path
        if Path(p).is_dir() and Path(p).name in ("site-packages", "dist-packages")
    }
    system = [d for d in SYSTEM if Path(d).exists()]
    dirs, links = exposed(need)
    binds = [*system, *sorted(p for p in dirs if not under(p, system))]
    links = sorted((p, to) for p, to in links.items() if not under(p, binds))
    return [
        bwrap,
        *(arg for p in binds for arg in ("--ro-bind", p, p)),
        *(arg for p, to in links for arg in ("--symlink", to, p)),
        *("--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"),
        *("--unshare-net", "--unshare-pid", "--die-with-parent"),
    ]


SANDBOX = []  # set in main, once the sandbox is known to work


OUTPUT_CAP = 64 << 20  # bytes a child may write: more kills it, a failed trace


def child(script_args, payload, timeout):
    with tempfile.TemporaryFile() as out:
        try:
            subprocess.run(
                [
                    *SANDBOX,
                    "/usr/bin/prlimit",
                    f"--fsize={OUTPUT_CAP}",
                    sys.executable,
                    "-I",
                    *script_args,
                ],
                input=json.dumps(payload).encode(),
                stdout=out,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                cwd=HERE,
                env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"},
                check=False,
            )
            out.seek(0)
            text = out.read(OUTPUT_CAP + 1).decode(errors="replace").strip()
            return json.loads(text.splitlines()[-1]) if text else None
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            return None


def inputs(item):
    """Given inputs, then fresh draws: 58 under every inferred property, 38 with one relaxed."""
    rng = random.Random(f"{SEED}:{item['id']}")
    given = item["given"]
    specs = extract.infer_invariants(given)
    holding = extract.holding_properties(specs)
    out, seen = [], set()
    for n in range(len(given) + 96):
        try:
            if n < len(given):
                args = given[n]
            elif n < len(given) + 58 or not holding:
                args = extract.mutate(rng, rng.choice(given), specs)
            else:
                args = extract.mutate(
                    rng,
                    rng.choice(given),
                    extract.relax(specs, holding[n % len(holding)]),
                )
        except (ValueError, IndexError, KeyError, TypeError, OverflowError):
            continue  # e.g. a list element past 2**63: only the given inputs are used
        key = json.dumps(args)
        if key not in seen and all(extract.in_domain(a) for a in args):
            seen.add(key)
            out.append({"args": args})
    return out


def candidates(item, traced, funnel):
    """One task per distinct in-domain, non-trivial value vector of a solution."""
    tests, best = traced["tests"], {}
    for node in traced["nodes"]:
        nid = str(node["nid"])
        seen = [
            (i, t["values"][nid]) for i, t in enumerate(tests) if nid in t["values"]
        ]
        if not seen:
            continue
        funnel["evaluated"] += 1
        if any(isinstance(v, str) for _, v in seen):
            funnel["out of domain"] += 1
        elif len(seen) < MIN_EXAMPLES:
            funnel["fewer than 10 examples"] += 1
        elif any(
            all(len(tests[i]["args"]) > k and tests[i]["args"][k] == v for i, v in seen)
            for k in range(3)
        ):
            funnel["equals an argument"] += 1
        else:
            shares = Counter(json.dumps(v) for _, v in seen)
            if len(shares) < 3 or shares.most_common(1)[0][1] > len(seen) / 2:
                funnel["nearly constant"] += 1
                continue
            key = json.dumps(seen)
            task = {
                "id": f"{item['id']}@{nid}",
                "parent": item["id"],
                "group": item["group"],
                "source": item["source"],
                "text": node["text"],
                "line": node["line"],
                "evaluated_once": all(tests[i]["counts"][nid] == 1 for i, _ in seen),
                "whole": all(tests[i]["ret"] == v for i, v in seen),
                "examples": [{"args": tests[i]["args"], "out": v} for i, v in seen],
            }
            if key not in best or node["steps"] < best[key][0]:
                best[key] = (node["steps"], task)
    return [t for _, t in best.values()]


def definitions(fn, params):
    """Locals assigned exactly once, by a plain top-level `name = expr`."""
    stores = Counter(
        n.id
        for n in ast.walk(fn)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    )
    stores.update(
        a.arg for n in ast.walk(fn) if isinstance(n, ast.arguments) for a in n.args
    )
    defs = {}
    for s in fn.body:
        target = None
        if (
            isinstance(s, ast.Assign)
            and len(s.targets) == 1
            and isinstance(s.targets[0], ast.Name)
        ):
            target = s.targets[0].id
        elif (
            isinstance(s, ast.AnnAssign)
            and isinstance(s.target, ast.Name)
            and s.value is not None
        ):
            target = s.target.id
        if target and stores[target] == 1 and target not in params:
            defs[target] = (s.value, s.lineno)
    return defs


def bound(e):
    names = {
        n.id
        for n in ast.walk(e)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }
    return names | {
        a.arg for n in ast.walk(e) if isinstance(n, ast.Lambda) for a in n.args.args
    }


def inline(e, defs, line, depth=0):
    skip = bound(e)

    class Sub(ast.NodeTransformer):
        def visit_Name(self, n):
            if (
                n.id in defs
                and n.id not in skip
                and defs[n.id][1] < line
                and depth < 12
            ):
                value, at = defs[n.id]
                return inline(copy.deepcopy(value), defs, at, depth + 1)
            return n

    return Sub().visit(e)


def steps(e):
    """Applications plus comprehension clauses, each distinct computation counted once.

    Two subtrees are one computation when they match once the variables bound
    inside them are numbered by position. A variable bound outside keeps its
    binder's own name, so `x % 2` under two different `for x` counts twice.
    """
    e, seen, count = rename(copy.deepcopy(e)), set(), 0

    def canon(n):
        local = {}
        for m in ast.walk(n):
            if isinstance(m, ast.Name) and isinstance(m.ctx, ast.Store):
                local.setdefault(m.id, f"_l{len(local)}")
            elif isinstance(m, ast.arg):
                local.setdefault(m.arg, f"_l{len(local)}")
        n = copy.deepcopy(n)
        for m in ast.walk(n):
            if isinstance(m, ast.Name) and m.id in local:
                m.id = local[m.id]
            elif isinstance(m, ast.arg) and m.arg in local:
                m.arg = local[m.arg]
        return ast.dump(n)

    def visit(n):
        nonlocal count
        if isinstance(n, (*APP, *COMPS)):
            c = canon(n)
            if c in seen:
                return
            seen.add(c)
            count += (
                len(n.ops)  # a <= x <= b is two comparisons
                if isinstance(n, ast.Compare)
                else len(n.values) - 1  # a and b and c is two
                if isinstance(n, ast.BoolOp)
                else 1
                if isinstance(n, APP)
                else sum(1 + len(g.ifs) for g in n.generators)
            )
        for child in ast.iter_child_nodes(n):
            visit(child)

    visit(e)
    return count


def regrade(run):
    """Recount `steps` in the graded files from their expressions, after a change to steps()."""
    for path in sorted(run.glob("graded-*.jsonl")):
        rows = [json.loads(line) for line in path.open()]
        for t in rows:
            t["steps"] = steps(ast.parse(t["expr"], mode="eval").body)
        path.write_text("".join(json.dumps(t) + "\n" for t in rows))
    (run / "regrade-commit.txt").write_text(git_head() + "\n")


def close(task, fn):
    params = [a.arg for a in fn.args.args if a.arg != "self"]
    e = inline(
        ast.parse(task["text"], mode="eval").body, definitions(fn, params), task["line"]
    )
    free = {
        n.id
        for n in ast.walk(e)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    } - bound(e)
    if not all(v in params or hasattr(builtins, v) for v in free):
        return None
    for n in ast.walk(e):
        if isinstance(n, ast.Name) and n.id in params and n.id not in bound(e):
            n.id = f"a{params.index(n.id)}"
    return ast.unparse(e), steps(e)


def one(item):
    funnel = Counter()
    job = {
        "src": item["solution"],
        "entry": item["entry"],
        "tests": inputs(item),
        "want": WANT,
    }
    traced = child([str(HERE / "trace_child.py")], job, 90)
    summary = {
        "id": item["id"],
        "group": item["group"],
        "source": item["source"],
        "sandbox": "bwrap" if SANDBOX else "none",
    }
    if not traced or not traced.get("ok"):
        return {
            **summary,
            "ok": False,
            "error": (traced or {}).get("error", "crash or timeout"),
        }, []
    tasks = candidates(item, traced, funnel)
    name = item["entry"].rsplit(".", 1)[-1].strip("()")
    fn = [
        n
        for n in ast.walk(ast.parse(item["solution"]))
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    ][-1]
    jobs = []
    for t in tasks:
        try:
            closed = close(t, fn)
        except (RecursionError, SyntaxError, ValueError):
            closed = None
        if closed:
            jobs.append({**t, "expr": closed[0], "steps": closed[1]})
    good = (child(["-c", VERIFY], jobs, 120) or [False] * len(jobs)) if jobs else []
    graded = [j for j, ok in zip(jobs, good, strict=True) if ok]
    summary.update(
        ok=True,
        steps_total=traced["steps_total"],
        passing=len(traced["tests"]),
        tried=traced["tried"],
        funnel=dict(funnel),
        tasks=len(tasks),
        once=sum(t["evaluated_once"] for t in tasks),
        closed=len(jobs),
        graded=len(graded),
    )
    return summary, graded


def one_or_error(item):
    try:
        return one(item)
    except Exception as e:
        return {
            "id": item["id"],
            "group": item["group"],
            "source": item["source"],
            "ok": False,
            "error": f"tracer:{type(e).__name__}:{e}"[:200],
        }, []


def whole_lines(path):
    """The rows of a file a killed run may have cut short in its last line."""
    rows = []
    if path.exists():
        for line in path.open():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return rows


def git_head():
    """The short commit, and "dirty" when tracked files differ from it."""

    def git(*args):
        done = subprocess.run(
            ["git", *args], capture_output=True, text=True, cwd=ROOT, check=False
        )
        return done.stdout.strip()

    dirty = git("status", "--porcelain", "--untracked-files=no")
    return git("rev-parse", "--short", "HEAD") + (" dirty" if dirty else "")


def main():
    run = Path(sys.argv[1]).resolve()
    if sys.argv[2:] == ["--regrade"]:
        return regrade(run)
    groups = sys.argv[2:] or GROUPS
    require_sandbox()
    items = [json.loads(line) for line in (run / "sources.jsonl").open()]
    with (run / "trace-commit.txt").open("a") as f:  # one line per trace run
        f.write(f"{git_head()} {' '.join(groups)}\n")
    trace(run, groups, items)


def starts(prefix):
    """Whether a sandbox prefix can start Python here."""
    return bool(prefix) and not (
        subprocess.run(
            [*prefix, sys.executable, "-I", "-c", "pass"],
            capture_output=True,
            check=False,
        ).returncode
    )


def require_sandbox():
    """Set SANDBOX, or stop if it does not start (WL_UNSANDBOXED=1 runs without one)."""
    SANDBOX[:] = sandbox()
    if starts(SANDBOX):
        return
    SANDBOX.clear()
    if os.environ.get("WL_UNSANDBOXED") != "1":
        sys.exit(
            "no working bubblewrap sandbox: install bwrap, or set WL_UNSANDBOXED=1 to run"
            " the downloaded solutions with this user's access"
        )


def trace(run, groups, items):
    for group in groups:
        todo = [it for it in items if it["group"] == group]
        if os.environ.get(
            "WL_LIMIT"
        ):  # a sample: the first N solutions in sha1(id) order
            todo = sorted(
                todo, key=lambda it: hashlib.sha1(it["id"].encode()).hexdigest()
            )[: int(os.environ["WL_LIMIT"])]
        log_path, out_path = (
            run / f"traced-{group}.jsonl",
            run / f"graded-{group}.jsonl",
        )
        mode = "w"
        if os.environ.get("WL_RESUME"):
            # Keep the solutions an interrupted run finished. A solution's graded rows are
            # written before its summary, so rows without a summary are redone.
            kept = whole_lines(log_path)
            done = {s["id"] for s in kept}
            rows = [t for t in whole_lines(out_path) if t["parent"] in done]
            for path, lines in ((out_path, rows), (log_path, kept)):
                part = path.with_suffix(".part")
                part.write_text("".join(json.dumps(x) + "\n" for x in lines))
                part.replace(path)  # atomic: an interrupt leaves the old file whole
            todo, mode = [it for it in todo if it["id"] not in done], "a"
        with (
            log_path.open(mode) as log,
            out_path.open(mode) as out,
            ThreadPoolExecutor(WORKERS) as ex,
        ):
            n = 0
            for summary, graded in ex.map(one_or_error, todo):
                for t in graded:
                    out.write(json.dumps(t) + "\n")
                out.flush()
                log.write(json.dumps(summary) + "\n")
                log.flush()
                n += len(graded)
        print(f"{group}: {len(todo)} solutions, {n} graded tasks", flush=True)


if __name__ == "__main__":
    main()
