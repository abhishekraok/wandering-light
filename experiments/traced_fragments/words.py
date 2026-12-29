"""Stack words with a single result, for search and replay as mark-28."""

from __future__ import annotations

from typing import NamedTuple

from wandering_light.macro_actions import expand_program


class Word(NamedTuple):
    name: str
    args: str  # deepest first, i for Int, l for Lst
    cost: int
    body: tuple[str, ...]
    commutes: bool


def vocabulary(*, lift=False) -> list[Word]:
    """Fixed library for both arms. Lift predicates to filters and maps.

    All bodies execute on the stack machine, including captured arguments.
    A binary map or filter consumes (list, value). Consing the value onto
    the quotation makes the body push it above the current element.
    """
    words = []

    def add(name, args, cost, body=None, *, symmetric=False):
        ops = expand_program((body or name).split())
        words.append(Word(name, args, cost, tuple(ops), symmetric))

    def group(names, args, cost, *, symmetric=False):
        for name in names.split():
            add(name, args, cost, symmetric=symmetric)

    group("0 1 2", "", 5)
    group("-1 3 4 5 6 7 8 9 10 16 32 100 1000", "", 9)
    group("nil", "", 8)
    group("inc dec neg abs sq", "i", 6)
    group(
        "triangle choose2 isqrt bitlen log2 popcount digit-sum digit-product factorial pow2",
        "i",
        12,
    )
    group("digits decimal-digits range range1", "i", 10)
    group("add mul min2 max2", "ii", 5, symmetric=True)
    group("sub div mod", "ii", 5)
    group("pow ceil-div range-between", "ii", 10)
    group("band bxor gcd lcm", "ii", 14, symmetric=True)
    group("len sum min max head last tail reverse sort dedup", "l", 6)
    group(
        "second third fourth fifth product flatten prefix-sums differences enumerate seconds from-digits adjacent",
        "l",
        10,
    )
    group("sort-by-head max-subarray-sum inversions", "l", 15)
    group("take drop-n at count index-of", "li", 7)
    group("remove1 cons nlargest nsmallest", "li", 10)
    group("zip cat", "ll", 8)
    group("dot", "ll", 10)
    group("pack2", "ii", 8)
    group("quote", "i", 8)
    add("drop-last", "l", 9, "reverse tail reverse")
    add("suffix", "li", 10, "[ reverse ] dip take reverse")
    add("without-suffix", "li", 10, "[ reverse ] dip drop-n reverse")
    add("slice-to", "li", 10, "slice-index take")
    add("slice-from", "li", 10, "slice-index drop-n")
    add("until", "ii", 10, "range swap drop-n")
    for name in [
        "even?",
        "odd?",
        "prime?",
        "null?",
        "eq?",
        "lt?",
        "gt?",
        "ge?",
        "le?",
        "divides?",
    ]:
        args = (
            "l"
            if name == "null?"
            else "i"
            if name in {"even?", "odd?", "prime?"}
            else "ii"
        )
        add(name, args, 10, f"{name} bool>int")
        if args == "i":
            add(f"filter-{name}", "l", 10, f"[ {name} ] filter")
            add(f"map-{name}", "l", 12, f"[ {name} bool>int ] map")
        elif args == "ii":
            add(f"filter-{name}", "li", 10, f"[ {name} ] swap cons filter")
    add("filter-ne", "li", 10, "[ eq? not ] swap cons filter")
    for name in [
        "inc",
        "dec",
        "neg",
        "abs",
        "sq",
        "len",
        "sum",
        "min",
        "max",
        "head",
        "last",
        "second",
        "tail",
        "reverse",
        "sort",
    ]:
        add(f"map-{name}", "l", 10, f"[ {name} ] map")
    for name in ["add", "sub", "mul", "div", "mod", "pow", "min2", "max2", "at"]:
        add(f"map-{name}", "li", 10, f"[ {name} ] swap cons map")
        add(f"pairs-{name}", "l", 12, f"[ unpack2 {name} ] map")
    for name in ["sub", "div", "mod", "pow"]:
        add(f"map-swap-{name}", "li", 11, f"[ swap {name} ] swap cons map")
    add("gather", "ll", 11, "[ swap at ] swap cons map")
    if lift:
        words.extend(lifted_words())
    return words


def copy_at(depth: int) -> list[str]:
    """Copy the item buried under 'depth' values without disturbing them."""
    if depth == 0:
        return ["dup"]
    if depth == 1:
        return ["over"]
    return ["[", *copy_at(depth - 1), "]", "dip", "swap"]


def expand_path(path: list[int], words: list[Word], height: int):
    """Resolve input copies at their actual stack depths, discard saved inputs."""
    program, actions = expand_term(path, words)
    return program + ("swap", "drop") * height, actions


def expand_term(path: list[int], words: list[Word], *, above=0):
    """Read beneath earlier results and leave the inputs for another expression."""
    program = []
    actions = []
    temps = 0
    for index in path:
        if index >= len(words):
            position = index - len(words)
            program.extend(copy_at(position + temps + above))
            actions.append(f"copy-{position}")
        else:
            word = words[index]
            temps -= len(word.args)
            if temps < 0:
                raise ValueError("stack underflow")
            program.extend(word.body)
            actions.append(word.name)
        temps += 1
    if temps != 1:
        raise ValueError("expected one result")
    return tuple(program), tuple(actions)


def lifted_words():
    """Lift scalar stack words into positions usually buried inside a quotation.

    Enumerating (index, item) lets the same predicate select *by* index
    or return indices of selected items. Closed unary bodies can be run
    conditionally without changing the VM or exposing any task identity.
    """
    extra = []

    def add(name, args, body):
        extra.append(Word(name, args, 13, tuple(expand_program(body.split())), False))

    for predicate in ("even?", "odd?", "prime?"):
        add(f"at-{predicate}", "l", f"enumerate [ head {predicate} ] filter seconds")
        add(
            f"where-{predicate}",
            "l",
            f"enumerate [ second {predicate} ] filter [ head ] map",
        )
    for predicate in ("eq?", "lt?", "gt?", "ge?", "le?", "divides?"):
        # Insert the captured argument just before the comparison.
        add(
            f"where-{predicate}",
            "li",
            f"[ enumerate ] dip [ second ] swap quote cat [ {predicate} ] cat filter [ head ] map",
        )
    for label, body in (
        ("member", "swap contains 1 eq?"),
        ("absent", "swap contains 0 eq?"),
    ):
        add(f"filter-{label}", "ll", f"[ {body} ] swap cons filter")
    add("filter-multiple", "li", "[ swap divides? ] swap cons filter")
    add("filter-nonmultiple", "li", "[ divides? not ] swap cons filter")
    add("map-constant", "li", "[ swap drop ] swap cons map")

    transforms = {
        "inc": "inc",
        "dec": "dec",
        "neg": "neg",
        "sq": "sq",
        "double": "dup add",
        "cube": "dup sq mul",
    }
    for name, body in transforms.items():
        for tag, guard in (
            ("even", "even?"),
            ("odd", "odd?"),
            ("pos", "0 gt?"),
            ("neg", "0 lt?"),
        ):
            add(f"if-{tag}-{name}", "l", f"[ [ {guard} ] [ {body} ] [ ] ifte ] map")
    for name in (
        "bitlen",
        "popcount",
        "isqrt",
        "digit-sum",
        "digit-product",
        "factorial",
        "pow2",
    ):
        add(f"map-{name}", "l", f"[ {name} ] map")
    return extra
