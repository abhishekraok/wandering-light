# ruff: noqa: SIM115
"""pytest plugin: trace calls to a library's public functions.

Env: TRACE_LIB (package name, e.g. toolz), TRACE_OUT (jsonl path).
Wraps every public Python function (package __all__) in every lib module
namespace, so test code, doctests and internal global-name calls all go through
the wrapper. Generator/iterator results are returned as a recording proxy so
lazy outputs, dataflow identity and internal calls during iteration are seen.
One JSON line per traced call, written at the end of each test item.
"""

import functools
import importlib
import itertools
import json
import os
import pkgutil
import sys
import types

LIB = os.environ["TRACE_LIB"]
OUT = open(os.environ["TRACE_OUT"], "w")
MAX_CALLS_PER_TEST = 3000
MAX_ITEMS = 30

STATE = {"test": None, "calls": [], "dropped": 0, "next_id": 0}
STACK = []  # active call ids (eager calls and proxies being advanced)
RESULT_OWNER = {}  # id(obj) -> (call_id, obj) for results of traced calls in current test


def ser(v, depth=0):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, int):
        return v if abs(v) < 2**53 else {"bigint": str(v)[:40]}
    if isinstance(v, float):
        return {"float": v}
    if isinstance(v, str):
        return {"str": v[:40]}
    if isinstance(v, IterProxy):
        return {"proxy": v._tr_call["id"]}
    if isinstance(v, (list, tuple, range)) and depth < 3:
        tag = type(v).__name__
        items = [ser(x, depth + 1) for x in itertools.islice(v, MAX_ITEMS)]
        out = {tag: items}
        if len(v) > MAX_ITEMS:
            out["len"] = len(v)
        return out
    if callable(v):
        n = getattr(v, "__name__", None)
        return {"callable": (n if isinstance(n, str) else type(v).__name__)[:40]}
    return {"type": type(v).__name__}


def intish(v, depth=0):
    """None if not int data; else True. Ints, bools, nested list/tuple/range of ints."""
    if isinstance(v, int):  # includes bool
        return True
    if isinstance(v, range):
        return True
    if isinstance(v, (list, tuple)) and depth < 4:
        return all(intish(x, depth + 1) for x in itertools.islice(v, 2000))
    return False


def kind(v):
    if isinstance(v, IterProxy):
        return "proxy"
    if intish(v):
        return "int"
    if callable(v) and not hasattr(v, "__next__"):
        return "callable"
    if hasattr(v, "__next__"):
        return "iter"
    return "other"


def is_iterator_to_proxy(r):
    if isinstance(r, types.GeneratorType):
        return True
    t = type(r)
    return (
        hasattr(r, "__next__")
        and t.__module__ in ("itertools", "builtins")
        and not isinstance(r, (list, tuple, str, dict, set))
    )


class IterProxy:
    __slots__ = ("__weakref__", "_tr_call", "_tr_it")

    def __init__(self, it, call):
        self._tr_it = it
        self._tr_call = call

    def __iter__(self):
        return self

    def __next__(self):
        STACK.append(self._tr_call["id"])
        try:
            x = next(self._tr_it)
        except StopIteration:
            self._tr_call["exhausted"] = True
            raise
        finally:
            STACK.pop()
        c = self._tr_call
        c["n_yielded"] += 1
        if len(c["yielded"]) < MAX_ITEMS:
            c["yielded"].append(ser(x))
            if not intish(x):
                c["yield_int"] = False
        return x

    def __getattr__(self, name):
        return getattr(self._tr_it, name)


def arg_sources(args):
    """Call ids whose result object appears among args (top level or one level inside list/tuple/dict)."""
    srcs = []
    for a in args:
        cands = [a]
        if isinstance(a, (list, tuple)):
            cands += list(a[:50])
        elif isinstance(a, dict):
            cands += list(itertools.islice(a.values(), 50))
        for c in cands:
            if isinstance(c, (int, float, str, bool, type(None))):
                continue  # identity is meaningless for interned scalars
            own = RESULT_OWNER.get(id(c))
            if own is not None and own[1] is c:
                srcs.append(own[0])
    return srcs


def make_wrapper(fn, qualname):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if STATE["test"] is None or len(STATE["calls"]) >= MAX_CALLS_PER_TEST:
            if STATE["test"] is not None:
                STATE["dropped"] += 1
            return fn(*args, **kwargs)
        cid = STATE["next_id"]
        STATE["next_id"] += 1
        allargs = list(args) + list(kwargs.values())
        call = {
            "id": cid,
            "fn": qualname,
            "parent": STACK[-1] if STACK else None,
            "args": [ser(a) for a in args],
            "kwargs": {k: ser(v) for k, v in kwargs.items()},
            "arg_kinds": [kind(a) for a in allargs],
            "src": arg_sources(allargs),
        }
        STATE["calls"].append(call)
        STACK.append(cid)
        try:
            r = fn(*args, **kwargs)
        except BaseException as e:
            call["exc"] = type(e).__name__
            raise
        finally:
            STACK.pop()
        if is_iterator_to_proxy(r):
            call.update(
                result_kind="iter",
                yielded=[],
                n_yielded=0,
                yield_int=True,
                exhausted=False,
            )
            r = IterProxy(r, call)
        else:
            call["result_kind"] = (
                "int" if intish(r) else ("callable" if callable(r) else "other")
            )
            call["result"] = ser(r)
        if not isinstance(r, (int, float, str, bool, type(None))):
            RESULT_OWNER[id(r)] = (cid, r)
        return r

    wrapper.__tr_original__ = fn
    return wrapper


def install():
    pkg = importlib.import_module(LIB)
    mods = [pkg]
    for m in pkgutil.walk_packages(pkg.__path__, LIB + "."):
        if ".tests" in m.name or m.name.endswith("tests"):
            continue
        try:
            mods.append(importlib.import_module(m.name))
        except Exception as e:
            print(f"[tracer] skip {m.name}: {e}", file=sys.stderr)
    if LIB == "boltons.iterutils":
        mods = [importlib.import_module(LIB)]
    public = {}
    # public = names in __all__ of the package or any submodule (toolz has no top-level __all__)
    for m in mods:
        for name in getattr(m, "__all__", []):
            obj = getattr(m, name, None)
            if (
                isinstance(obj, types.FunctionType)
                and obj.__module__.startswith(LIB.split(".")[0])
                and obj not in public
            ):
                public[obj] = make_wrapper(obj, name)
    n_repl = 0
    curry = getattr(sys.modules.get("toolz"), "curry", None)
    for m in mods:
        for k, v in list(vars(m).items()):
            try:
                if v in public:
                    setattr(m, k, public[v])
                    n_repl += 1
                elif curry is not None and isinstance(v, curry) and v.func in public:
                    setattr(m, k, curry(public[v.func], *v.args, **(v.keywords or {})))
                    n_repl += 1
            except TypeError:  # unhashable
                pass
    print(
        f"[tracer] {LIB}: {len(public)} public functions wrapped, {n_repl} bindings",
        file=sys.stderr,
    )
    OUT.write(
        json.dumps(
            {"meta": True, "lib": LIB, "public": sorted(w.__name__ for w in public)}
        )
        + "\n"
    )


install()


def flush(nodeid, outcome):
    for c in STATE["calls"]:
        c["test"] = nodeid
        OUT.write(json.dumps(c) + "\n")
    if STATE["dropped"]:
        OUT.write(json.dumps({"dropped": STATE["dropped"], "test": nodeid}) + "\n")
    OUT.write(json.dumps({"test_end": nodeid, "outcome": outcome}) + "\n")
    STATE.update(test=None, calls=[], dropped=0)
    RESULT_OWNER.clear()
    STACK.clear()


import pytest  # noqa: E402


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    STATE.update(test=item.nodeid, calls=[], dropped=0)
    RESULT_OWNER.clear()
    outcome = yield
    STATE["test"] = None  # stop recording; proxies consumed later are not seen
    flush(item.nodeid, "failed" if outcome.excinfo else "passed")


def pytest_sessionfinish(session):
    OUT.flush()
