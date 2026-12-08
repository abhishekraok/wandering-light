"""Run one reference solution on its tests, recording every intermediate value.

stdin: JSON {"src", "entry", "tests": [{"args"[, "out"]}], "want"}.  stdout: one JSON object.
A test without "out" passes if the call returns; the run stops after `want`
passing tests or DEADLINE seconds. Only passing tests are written.
Every expression in the entry function's body is wrapped in a recorder. A
node's value for a test is its last evaluation in that test. Executed the way
experiments/world_behaviours/extract.py executes reference solutions (exec in
a fresh namespace, signal.alarm per call), under an address-space limit.
"""

import ast
import copy
import json
import resource
import signal
import sys
import time

resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
ALARM = 1
DEADLINE = 15
APP_EXPR = (
    ast.Call,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.Subscript,
    ast.IfExp,
)
COMPS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
NESTED = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


class Alarm(BaseException):
    pass


def _alarm(*_):
    raise Alarm()


signal.signal(signal.SIGALRM, _alarm)


def start(n):
    return (n.lineno, n.col_offset)


def end(n):
    return (n.end_lineno, n.end_col_offset)


def walk_body(fn):
    """Nodes of a function body, not its nested defs' bodies."""
    stack = list(fn.body)
    while stack:
        n = stack.pop()
        yield n
        if not isinstance(n, NESTED):
            stack.extend(ast.iter_child_nodes(n))


def applications(fn):
    """(kind, position, start) per application: a call, operator, subscript, loop, `if` or comprehension clause.

    kind "after": applied once its own text has been evaluated (expressions, `x += e`).
    kind "before": applied before what it contains (loop and `if` headers, comprehension clauses).
    """
    out = []
    for n in walk_body(fn):
        if (
            isinstance(n, APP_EXPR)
            and not isinstance(getattr(n, "ctx", None), (ast.Store, ast.Del))
        ) or isinstance(n, ast.AugAssign):
            out.append(("after", end(n), start(n)))
        elif isinstance(n, (ast.For, ast.While, ast.If)):
            out.append(("before", start(n), start(n)))
        elif isinstance(n, COMPS):
            for g in n.generators:
                out.extend([("before", start(n), start(n))] * (1 + len(g.ifs)))
    return out


def prefix_steps(apps, node):
    """Applications textually done by the time `node` has its value."""
    s, e = start(node), end(node)
    return sum(
        (pos < e or (pos == e and st >= s)) if kind == "after" else pos <= s
        for kind, pos, st in apps
    )


class Wrap(ast.NodeTransformer):
    def __init__(self, apps):
        self.apps, self.nodes = apps, []

    def record(self, original, new):
        nid = len(self.nodes)
        self.nodes.append(
            {
                "nid": nid,
                "kind": type(original).__name__,
                "text": ast.unparse(original),
                "line": original.lineno,
                "steps": prefix_steps(self.apps, original),
                "app": isinstance(original, APP_EXPR),
            }
        )
        call = ast.Call(
            func=ast.Name("wl_rec", ast.Load()),
            args=[ast.Constant(nid), new],
            keywords=[],
        )
        return ast.copy_location(call, original)

    def visit(self, node):
        if isinstance(node, (*NESTED, ast.JoinedStr, ast.Match)):
            return node
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                node.value = self.visit(node.value)
            return node
        if not isinstance(node, ast.expr):
            return self.generic_visit(node)
        original = copy.deepcopy(node)
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute):
                node.func.value = self.visit(node.func.value)
            elif not isinstance(node.func, ast.Name):
                node.func = self.visit(node.func)
            node.args = [self.visit(a) for a in node.args]
            for k in node.keywords:
                k.value = self.visit(k.value)
        else:
            self.generic_visit(node)
        if isinstance(node, (ast.Constant, ast.Slice, ast.Starred, ast.Lambda)):
            return node
        if isinstance(getattr(node, "ctx", None), (ast.Store, ast.Del)):
            return node
        return self.record(original, node)


def snap(v):
    """The value if it is in the world-v3 domain (extract.in_domain), else a type marker."""
    if isinstance(v, bool):
        return "!bool"
    if isinstance(v, int):
        return v if abs(v) < 10**6 else "!bigint"
    in_range = isinstance(v, (list, tuple)) and len(v) <= 12
    if in_range and all(isinstance(x, int) and not isinstance(x, bool) for x in v):
        return list(v)
    return "!" + type(v).__name__


def plain(r):
    return list(r) if isinstance(r, tuple) else r


def main():
    job = json.load(sys.stdin)
    src, entry, tests = job["src"], job["entry"], job["tests"]
    name = entry.rsplit(".", 1)[-1].strip("()")
    tree = ast.parse(src)
    defs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == name
    ]
    if not defs:
        print(json.dumps({"ok": False, "error": "no-entry-def"}))
        return
    fn_def = defs[-1]
    apps = applications(fn_def)
    wrap = Wrap(apps)
    fn_def.body = [wrap.visit(s) for s in fn_def.body]
    ast.fix_missing_locations(tree)
    last, count = {}, {}

    def rec(nid, v):
        count[nid] = count.get(nid, 0) + 1
        last[nid] = snap(v)
        return v

    ns = {"__name__": "__sol__", "wl_rec": rec, "print": lambda *a, **k: None}
    try:
        signal.alarm(ALARM)
        exec(compile(tree, "<sol>", "exec"), ns)
        fn = eval(compile(entry, "<entry>", "eval"), ns)
        signal.alarm(0)
    except BaseException as e:
        signal.alarm(0)
        print(json.dumps({"ok": False, "error": f"load:{type(e).__name__}:{e}"[:200]}))
        return
    rows, began, tried = [], time.monotonic(), 0
    for t in tests:
        if (
            len(rows) >= job.get("want", len(tests))
            or time.monotonic() - began > DEADLINE
        ):
            break
        tried += 1
        last.clear()
        count.clear()
        signal.alarm(ALARM)
        try:
            ret = plain(fn(*json.loads(json.dumps(t["args"]))))
            ok = "out" not in t or ret == t["out"]
        except BaseException:
            ok = False
        finally:
            signal.alarm(0)
        if ok:
            rows.append(
                {
                    "args": t["args"],
                    "ret": snap(ret),
                    "ok": True,
                    "values": dict(last),
                    "counts": dict(count),
                }
            )
    print(
        json.dumps(
            {
                "ok": True,
                "steps_total": len(apps),
                "nodes": wrap.nodes,
                "tests": rows,
                "tried": tried,
            }
        )
    )


main()
