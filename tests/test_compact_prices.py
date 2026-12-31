import numpy as np
import pytest

from experiments.compact_prices import logits, pack, unpack


def model(weight):
    n, k = weight.shape
    return {
        "prior": np.zeros(k),
        "center": np.zeros(n),
        "scale": np.ones(n),
        "weight": weight,
    }


@pytest.mark.parametrize("bits", range(2, 9))
def test_signed_codes_and_tail_padding(bits):
    w = np.array([[1.0, -1.0, 0], [0, 0, 0], [-0.83, 0, 0], [0.8, 0.8, 0]])
    original = model(w)
    packed = pack(original, bits)
    assert len(packed["payload"]) == (bits * 9 + 7) // 8
    decoded = unpack(packed)
    scale = 2 ** (bits - 1) - 1
    x = np.array([0.7, -0.2, 0.1, -0.4])
    np.testing.assert_array_equal(decoded["features"], [0, 2, 3])
    np.testing.assert_allclose(logits(decoded, x), x @ np.rint(w * scale) / scale)
    np.testing.assert_allclose(logits(original, x), x @ w)
    with pytest.raises(ValueError, match="length"):
        unpack(packed | {"payload": packed["payload"][:-1]})


def test_empty_weights_keep_the_prior():
    x = np.zeros((2, 3))
    data = model(np.zeros((3, 1)))
    data["prior"][0] = -2.5
    state = pack(data, 3, calibration=x)
    assert state["payload"] == b""
    np.testing.assert_array_equal(logits(unpack(state), x[0]), data["prior"])


def test_compensation_uses_standardized_training_features():
    # Two features always fire together. Rounding each to zero loses their sum.
    state = model(np.array([[0.15], [0.15], [1.0]]))
    state["center"] = np.array([4, 2, 0])
    state["scale"] = np.array([2, 1, 1])
    x = np.array([6, 3, 0])
    original = logits(state, x)
    corrected = unpack(pack(state, 3, calibration=x[None, :]))
    plain = unpack(pack(state, 3))
    np.testing.assert_allclose(original, [0.3])
    np.testing.assert_allclose(logits(plain, x), [0])
    np.testing.assert_allclose(logits(corrected, x), [1 / 3])
    np.testing.assert_allclose(logits(state, x), original)
