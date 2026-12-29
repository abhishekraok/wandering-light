"""Turn a fit to completed search columns into a standalone mark-28 program."""

import signal

from experiments.learned_words.run import GRADE_SECONDS, _alarm
from wandering_light.macro_actions import expand_program
from wandering_light.stack_machine import Int, parse_stack, run_body
from wandering_light.stack_pbe import BASIS, run_program

from .search import OutputFit
from .words import expand_path, expand_term


def _integer(n):
    if abs(n) <= 1:
        return [str(n)] if n >= 0 else ["0", "1", "sub"]
    code = ["1"]
    for bit in bin(abs(n))[3:]:
        code.extend(["dup", "add"])
        if bit == "1":
            code.extend(["1", "add"])
    return code if n >= 0 else [*code, "0", "swap", "sub"]


def _list(items):
    code = ["nil"]
    for v in reversed(items):
        code.extend([*_integer(v.value), "cons"])
    return code


def _finish(fit):
    code = []
    if fit.offset:
        code.extend([*_integer(abs(fit.offset)), "add" if fit.offset > 0 else "sub"])
    if fit.denominator != 1:
        code.extend([*_integer(fit.denominator), "div"])
    return code


def _single(fit, words, height, goal):
    expr, actions = expand_path(fit.x[: fit.nx], words, height)
    body = [] if fit.a == 1 else [*_integer(fit.a), "mul"]
    body += _finish(fit)
    if fit.x_list and body:
        body = ["[", *body, "]", "map"]
    elif fit.y_list and not fit.x_list:
        body.extend(["nil", "swap", "cons"])
    if fit.left:
        body.extend([*_list(goal.items[: fit.left]), "swap", "cat"])
    if fit.right:
        body.extend([*_list(goal.items[-fit.right :]), "cat"])
    return [*expr, *body], actions


def _pair(fit, words, height):
    x, z = fit.x[: fit.nx], fit.z[: fit.nz]
    a, b = fit.a, fit.b
    if fit.z_list and not fit.x_list:
        x, z, a, b = z, x, b, a  # put a list under the captured scalar
    # Evaluate both on the same inputs. The first result buries the inputs
    # one level deeper for every read made by the second expression.
    u, left = expand_term(x, words)
    v, right = expand_term(z, words, above=1)
    code = []
    if abs(b) != 1:
        code.extend([*_integer(abs(b)), "mul"])
    if abs(a) != 1:
        code.extend(["swap", *_integer(abs(a)), "mul", "swap"])
    if a > 0:
        code.append("add" if b > 0 else "sub")
    elif b > 0:
        code.extend(["swap", "sub"])
    else:
        code.extend(["add", "0", "swap", "sub"])
    code += _finish(fit)
    if fit.x_list and fit.z_list:
        code = [
            *expand_program(["zip"]),
            "[",
            *expand_program(["unpack2"]),
            *code,
            "]",
            "map",
        ]
    elif fit.y_list:
        code = ["[", *code, "]", "swap", "cons", "map"]
    return [*u, *v, *code] + ["swap", "drop"] * height, left + right


def compile_fit(fit: OutputFit, words, height, goal):
    if fit.kind == OutputFit.CONSTANT:
        body = _integer(goal.value) if isinstance(goal, Int) else _list(goal.items)
        return ["drop"] * height + body, ()
    if fit.kind == OutputFit.SINGLE:
        return _single(fit, words, height, goal)
    if fit.kind == OutputFit.PAIR:
        return _pair(fit, words, height)
    raise ValueError("expected an output fit")


def complete(row, fit: OutputFit, words, inputs, outputs):
    """Give direct and indexed answers priority. Verify using only shown pairs."""
    if not fit.kind or row["program"] is not None:
        return
    if row["termination"] not in {"budget", "exhausted", "unsupported"}:
        return  # Never hide an interrupted search or a failed indexed call.
    xs = [parse_stack(s, basis=BASIS) for s in inputs]
    ys = [parse_stack(s, basis=BASIS) for s in outputs]
    code, actions = compile_fit(fit, words, len(xs[0]), ys[0][0])
    program = tuple(code)
    run_body.cache_clear()
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(GRADE_SECONDS)
    try:
        for x, y in zip(xs, ys, strict=True):
            z = run_program(program, x)
            if isinstance(z, str) or z[0] != y:
                return
    finally:
        signal.alarm(0)
        run_body.cache_clear()
    row.update(
        program=program,
        actions=(*actions, "affine"),
        termination="found",
        cost=fit.price,
        affine={
            OutputFit.CONSTANT: "constant",
            OutputFit.SINGLE: "single",
            OutputFit.PAIR: "pair",
        }[fit.kind],
    )
