# ruff: noqa: PIE810
"""Run one reference solution on its tests; report its static shape and traced counts.

stdin: JSON {"src", "entry", "tests": [{"args", "out"}]}.  stdout: one JSON object.
Executed the way experiments/world_behaviours/extract.py executes reference
solutions (exec in a fresh namespace, signal.alarm per call), in a subprocess
the driver kills after a wall-clock timeout, under an address-space limit.
"""

import ast
import builtins
import dis
import json
import resource
import signal
import sys
import types

resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))

SOL = "<sol>"
UNTRACED_ALARM = 2
TRACED_ALARM = 10
EVENT_CAP = 300_000  # executed applications per test before the count is censored

APP_OPS = {
    "CALL",
    "CALL_FUNCTION_EX",
    "BINARY_OP",
    "COMPARE_OP",
    "IS_OP",
    "CONTAINS_OP",
    "UNARY_NEGATIVE",
    "UNARY_NOT",
    "UNARY_INVERT",
    "BINARY_SUBSCR",
    "BINARY_SLICE",
    "STORE_SUBSCR",
    "STORE_SLICE",
    "DELETE_SUBSCR",
}
MUTATORS = {
    "append",
    "extend",
    "pop",
    "insert",
    "remove",
    "add",
    "update",
    "sort",
    "reverse",
    "setdefault",
    "clear",
    "appendleft",
    "popleft",
    "discard",
    "heappush",
    "heappop",
    "heapify",
    "heapreplace",
    "heappushpop",
    "insort",
    "insort_left",
    "insort_right",
    "rotate",
    "difference_update",
    "intersection_update",
    "__setitem__",
}


class Alarm(BaseException):
    pass


def _alarm(*_):
    raise Alarm()


signal.signal(signal.SIGALRM, _alarm)


def key(node):
    return (node.lineno, node.end_lineno, node.col_offset, node.end_col_offset)


def modname(obj):
    m = getattr(obj, "__module__", None) or ""
    m = m.lstrip("_")
    return {"collections.abc": "collections", "abc": "collections"}.get(m, m)


def label_obj(obj, fallback):
    if isinstance(obj, types.ModuleType):
        return None
    m = modname(obj)
    q = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", fallback)
    if m in ("builtins", ""):
        return q
    return f"{m}.{q}"


# --------------------------------------------------------------------------- static


def body_nodes(fn):
    """Walk a function body, not its annotations, not nested defs' bodies."""
    out, stack = [], list(fn.body)
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.append(n)  # the def statement itself, not its body
            continue
        out.append(n)
        for field, value in ast.iter_fields(n):
            if field in ("annotation", "returns", "type_comment"):
                continue
            if isinstance(value, ast.AST):
                stack.append(value)
            elif isinstance(value, list):
                stack.extend(v for v in value if isinstance(v, ast.AST))
    return out


def local_names(fn):
    names = {a.arg for a in fn.args.args + fn.args.kwonlyargs + fn.args.posonlyargs}
    if fn.args.vararg:
        names.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        names.add(fn.args.kwarg.arg)
    for n in body_nodes(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            names.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(n.name)
        elif isinstance(n, ast.Lambda):
            names.update(a.arg for a in n.args.args)
    return names


def analyse(tree, ns, entry_name):
    defs = {}  # name -> list of FunctionDef (module, class methods, nested)
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.setdefault(n.name, []).append(n)
    if entry_name not in defs:
        return None
    entry = defs[entry_name][-1]
    reach, todo, edges = [], [entry], {}
    seen = {id(entry)}
    calls = {}  # node key -> dict(kind, label)
    while todo:
        fn = todo.pop()
        reach.append(fn)
        locals_ = local_names(fn)
        edges[fn.name] = set()
        for n in body_nodes(fn):
            if not isinstance(n, ast.Call):
                continue
            f = n.func
            kind, label, target = "other", "?call", None
            if isinstance(f, ast.Name):
                if (
                    f.id in defs
                ):  # any def in the source, incl. a nested def calling itself
                    kind, label, target = "user", f.id, f.id
                elif f.id in locals_:
                    kind, label = "user", f.id  # a lambda or parameter called
                else:
                    obj = ns.get(f.id, getattr(builtins, f.id, None))
                    if obj is None or hasattr(builtins, f.id):
                        # LeetCode's prompt star-imports operator/math, shadowing abs, pow
                        kind, label = "lib", f.id
                    elif (
                        getattr(getattr(obj, "__code__", None), "co_filename", "")
                        == SOL
                    ):
                        kind, label = "user", f.id
                    elif isinstance(obj, type) and modname(obj) in ("", "__main__"):
                        kind, label = "user", f.id  # class defined in the solution
                    else:
                        kind, label = "lib", label_obj(obj, f.id) or f.id
            elif isinstance(f, ast.Attribute):
                v = f.value
                if isinstance(v, ast.Name) and v.id == "self":
                    kind, label = "user", f.attr
                    target = f.attr if f.attr in defs else None
                elif (
                    isinstance(v, ast.Name)
                    and v.id not in locals_
                    and isinstance(ns.get(v.id), types.ModuleType)
                ):
                    mod = ns[v.id]
                    obj = getattr(mod, f.attr, None)
                    kind = "lib"
                    label = (
                        label_obj(obj, f.attr) if obj is not None else None
                    ) or f"{mod.__name__}.{f.attr}"
                else:
                    kind, label = "method", f"?.{f.attr}"
            calls[key(n)] = {
                "kind": kind,
                "label": label,
                "attr": getattr(f, "attr", None),
            }
            if target:
                edges[fn.name].add(target)
                for d in defs.get(target, []):
                    if id(d) not in seen:
                        seen.add(id(d))
                        todo.append(d)

    # recursion: a cycle in the call graph among reachable defs
    def cyclic(start):
        stack, visited = [start], set()
        while stack:
            x = stack.pop()
            for y in edges.get(x, ()):
                if y == start:
                    return True
                if y not in visited:
                    visited.add(y)
                    stack.append(y)
        return False

    recursive = any(cyclic(fn.name) for fn in reach)
    f = dict.fromkeys(
        [
            "for",
            "while",
            "if",
            "ifexp",
            "comp",
            "comp_if",
            "lambda",
            "try",
            "augassign",
            "subscript_store",
            "mutator_calls",
            "reassigned",
            "nested_def",
            "global",
            "binop",
            "unop",
            "compare",
            "boolop",
            "subscript",
            "lib_calls",
            "method_calls",
            "user_calls",
            "other_calls",
            "leaves",
            "non_pipeline_stmts",
            "guard_ifs",
            "returns",
        ],
        0,
    )
    for fn in reach:
        assigned = {}
        stmts = fn.body
        if (
            stmts
            and isinstance(stmts[0], ast.Expr)
            and isinstance(getattr(stmts[0], "value", None), ast.Constant)
        ):
            stmts = stmts[1:]
        for i, s in enumerate(stmts):
            ok = isinstance(
                s, (ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom, ast.Pass)
            ) or (isinstance(s, ast.Return) and i == len(stmts) - 1)
            if isinstance(s, ast.Assign) and not all(
                isinstance(t, (ast.Name, ast.Tuple)) for t in s.targets
            ):
                ok = False
            if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                ok = True  # a helper; judged on its own if reachable
            if not ok:
                f["non_pipeline_stmts"] += 1
                if (
                    isinstance(s, ast.If)
                    and all(isinstance(b, ast.Return) for b in s.body)
                    and all(isinstance(b, (ast.Return, ast.If)) for b in s.orelse)
                ):
                    f["guard_ifs"] += 1
        for n in body_nodes(fn):
            t = type(n)
            if t in (ast.For, ast.AsyncFor):
                f["for"] += 1
            elif t is ast.While:
                f["while"] += 1
            elif t is ast.If:
                f["if"] += 1
            elif t is ast.IfExp:
                f["ifexp"] += 1
            elif t in (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp):
                f["comp"] += len(n.generators)
                f["comp_if"] += sum(len(g.ifs) for g in n.generators)
            elif t is ast.Lambda:
                f["lambda"] += 1
            elif t in (ast.Try, getattr(ast, "TryStar", ast.Try)):
                f["try"] += 1
            elif t is ast.AugAssign:
                f["augassign"] += 1
            elif t in (ast.Global, ast.Nonlocal):
                f["global"] += 1
            elif t in (ast.FunctionDef, ast.AsyncFunctionDef):
                f["nested_def"] += 1
            elif t is ast.Return:
                f["returns"] += 1
            elif t is ast.BinOp:
                f["binop"] += 1
            elif t is ast.UnaryOp:
                if not (
                    isinstance(n.op, ast.USub) and isinstance(n.operand, ast.Constant)
                ):
                    f["unop"] += 1
            elif t is ast.Compare:
                f["compare"] += len(n.ops)
            elif t is ast.BoolOp:
                f["boolop"] += len(n.values) - 1
            elif t is ast.Subscript:
                f["subscript"] += 1
                if not isinstance(n.ctx, ast.Load):
                    f["subscript_store"] += 1
            elif (t is ast.Name and isinstance(n.ctx, ast.Load)) or t is ast.Constant:
                f["leaves"] += 1
            elif t is ast.Call:
                c = calls[key(n)]
                f[
                    {
                        "lib": "lib_calls",
                        "method": "method_calls",
                        "user": "user_calls",
                        "other": "other_calls",
                    }[c["kind"]]
                ] += 1
                if c["attr"] in MUTATORS or c["label"].split(".")[-1] in MUTATORS:
                    f["mutator_calls"] += 1
            if (t is ast.Name and isinstance(n.ctx, ast.Store)) or t is ast.arg:
                pass
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                assigned[n.id] = assigned.get(n.id, 0) + 1
        loop_targets = set()
        for n in body_nodes(fn):
            if isinstance(n, (ast.For, ast.comprehension)):
                loop_targets |= {
                    x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)
                }
        f["reassigned"] += sum(
            1 for k, v in assigned.items() if v > 1 and k not in loop_targets
        )
    f["functions"] = len(reach)
    f["recursive"] = int(recursive)
    return f, calls, [fn.name for fn in reach]


def classify(f):
    imperative = (
        f["for"]
        + f["while"]
        + f["try"]
        + f["augassign"]
        + f["subscript_store"]
        + f["mutator_calls"]
        + f["reassigned"]
        + f["global"]
        + f["recursive"]
    )
    if imperative == 0 and f["non_pipeline_stmts"] == 0 and f["ifexp"] == 0:
        return "pipeline"
    if imperative == 0 and f["non_pipeline_stmts"] == f["guard_ifs"]:
        return "pipeline+cond"
    return "other"


def reasons(f):
    r = []
    for k in (
        "for",
        "while",
        "recursive",
        "augassign",
        "subscript_store",
        "mutator_calls",
        "reassigned",
        "try",
        "global",
    ):
        if f[k]:
            r.append(k)
    if not r and (f["if"] or f["ifexp"]):
        r.append("conditional")
    if not r and f["non_pipeline_stmts"]:
        r.append("statement")
    return r


# --------------------------------------------------------------------------- dynamic

_code_cache = {}


def instrs(code):
    d = _code_cache.get(code)
    if d is None:
        d = {i.offset: (i.opname, i.positions) for i in dis.get_instructions(code)}
        _code_cache[code] = d
    return d


class Tracer:
    def __init__(self):
        self.counts = {}  # (opname, poskey) -> n
        self.labels = {}  # poskey -> dynamic callable label
        self.n = 0
        self.stop = False

    def local(self, frame, event, arg):
        if self.stop:
            frame.f_trace_opcodes = False
            return None
        if event == "opcode":
            op, pos = instrs(frame.f_code).get(frame.f_lasti, (None, None))
            if op in APP_OPS:
                k = (
                    op,
                    (pos.lineno, pos.end_lineno, pos.col_offset, pos.end_col_offset),
                )
                self.counts[k] = self.counts.get(k, 0) + 1
                self.n += 1
                if self.n >= EVENT_CAP:
                    self.stop = True
        return self.local

    def glob(self, frame, event, arg):
        if self.stop or frame.f_code.co_filename != SOL:
            return None
        frame.f_trace_opcodes = True
        return self.local

    def prof(self, frame, event, arg):
        if event == "c_call":
            if frame.f_code.co_filename != SOL:
                return
            self_ = getattr(arg, "__self__", None)
            if isinstance(self_, types.ModuleType) or self_ is None:
                lab = label_obj(arg, getattr(arg, "__name__", "?"))
            else:
                lab = f"{type(self_).__name__}.{arg.__name__}"
        elif event == "call":
            back = frame.f_back
            if (
                frame.f_code.co_filename == SOL
                or back is None
                or back.f_code.co_filename != SOL
            ):
                return
            m = frame.f_globals.get("__name__", "?").lstrip("_")
            q = frame.f_code.co_qualname
            if q.endswith(".__init__") or q.endswith(".__new__"):
                q = q.rsplit(".", 1)[0]
            lab = f"{m}.{q}"
            frame = back
        else:
            return
        op, pos = instrs(frame.f_code).get(frame.f_lasti, (None, None))
        if pos is not None and op in ("CALL", "CALL_FUNCTION_EX"):
            self.labels.setdefault(
                (pos.lineno, pos.end_lineno, pos.col_offset, pos.end_col_offset), lab
            )


def plain(r):
    if isinstance(r, tuple):
        r = list(r)
    return r


def main():
    job = json.load(sys.stdin)
    src, entry, tests = job["src"], job["entry"], job["tests"]
    out = {"ok": False}
    try:
        tree = ast.parse(src)
        ns = {"__name__": "__sol__"}
        signal.alarm(10)
        exec(compile(src, SOL, "exec"), ns)
        fn = eval(compile(entry, "<entry>", "eval"), ns)
        signal.alarm(0)
    except BaseException as e:
        signal.alarm(0)
        out["error"] = f"load:{type(e).__name__}"
        print(json.dumps(out))
        return
    entry_name = entry.rsplit(".", 1)[-1].strip("()")
    res = analyse(tree, ns, entry_name)
    if res is None:
        out["error"] = "no-entry-def"
        print(json.dumps(out))
        return
    f, calls, reach = res
    # untraced: correctness
    passed, errors = 0, 0
    for t in tests:
        signal.alarm(UNTRACED_ALARM)
        try:
            r = plain(fn(*json.loads(json.dumps(t["args"]))))
            passed += int(r == t["out"])
        except BaseException:
            errors += 1
        finally:
            signal.alarm(0)
    # traced
    per_test, label_map, censored = [], {}, 0
    # the first traced call after settrace sees no opcode events on 3.12: warm up on test 0
    for i, t in enumerate(tests[:1] + tests):
        tr = Tracer()
        signal.alarm(TRACED_ALARM)
        try:
            sys.setprofile(tr.prof)
            sys.settrace(tr.glob)
            fn(*json.loads(json.dumps(t["args"])))
        except BaseException:
            tr.stop = True
        finally:
            sys.settrace(None)
            sys.setprofile(None)
            signal.alarm(0)
        label_map.update(tr.labels)
        if i == 0:
            continue
        if tr.stop:
            censored += 1
            continue
        apps = sum(tr.counts.values())
        lib = 0
        for (op, pos), n in tr.counts.items():
            if op in ("CALL", "CALL_FUNCTION_EX") and calls.get(pos, {}).get(
                "kind"
            ) in ("lib", "method"):
                lib += n
        per_test.append([apps, lib])
    # resolve call-site labels: static for named lib calls, dynamic for methods
    sites = []
    for pos, c in calls.items():
        lab = c["label"]
        if c["kind"] == "method" and pos in label_map:
            lab = label_map[pos]
        elif (
            c["kind"] == "lib"
            and pos in label_map
            and "." not in lab
            and not hasattr(builtins, lab)
        ):
            lab = label_map[
                pos
            ]  # e.g. a function-local `from math import factorial as fact`
        elif c["kind"] == "lib" and pos in label_map and "?" in lab:
            lab = label_map[pos]
        if c["kind"] in ("lib", "method"):
            sites.append(lab)
    out.update(
        ok=True,
        static=f,
        shape=classify(f),
        reasons=reasons(f),
        reach=reach,
        passed=passed,
        errors=errors,
        n_tests=len(tests),
        executed=per_test,
        censored=censored,
        callables=sites,
    )
    print(json.dumps(out))


main()
