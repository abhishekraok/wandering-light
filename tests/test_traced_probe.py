from experiments.traced_fragments.probe import Probe
from wandering_light.stack_machine import Bool, Int, Lst


def test_chunks_keep_input_order_and_isolate_unsupported_pairs():
    probe = Probe()
    pairs = [(Int(i), Int(-2)) for i in range(40)]
    pairs[15] = (Int(1 << 63), Int(-2))
    pairs[16] = (Int(3),)
    expected = [None if i in (15, 16) else Int(i - 2) for i in range(40)]
    assert probe(("add",), pairs) == expected
    assert probe(("unknown",), pairs[:1]) == [None]
    assert probe(("add",), []) == []


def test_single_result_and_runtime_captured_list():
    probe = Probe()
    xs = Lst((Int(-3), Int(7)))
    body = ("[", "add", "]", "swap", "cons", "map")
    expected = [Lst((Int(-1), Int(9))), Lst((Int(-8), Int(2)))]
    assert probe(body, [(xs, Int(2)), (xs, Int(-5))]) == expected
    assert probe(("1", "0"), [()]) == [None]
    assert probe(("true",), [()]) == [None]
    nested = Lst((Lst((Bool(True), Int(-1))), Lst(())))
    assert probe((), [(nested,), ()]) == [nested, None]


def test_fuel_resets_at_the_exact_native_boundary():
    probe = Probe()
    body = ("[", *(("dup", "drop") * 6), "]", "map")
    small = Lst((Int(2),) * 169)
    large = Lst((Int(2),) * 170)
    assert probe(body, [(small,), (large,), (small,)]) == [small, None, small]
