"""Pack a linear search policy for storage. Only the weight matrix loses precision."""

import numpy as np


def _round(weight, limit, scale, calibration):
    if calibration is None:
        return np.rint(weight / scale).astype(np.int8)

    # GPTQ (Frantar et al., 2022), with features in their original order.
    # The i-th row of this triangular factor gives the minimum square-error
    # correction over the remaining coefficients, keeping earlier ones fixed.
    h = calibration.T @ calibration
    diag = h.diagonal()
    if not np.any(diag):
        return np.rint(weight / scale).astype(np.int8)
    h += 0.01 * diag[diag > 0].mean() * np.eye(len(h))
    factor = np.linalg.cholesky(np.linalg.inv(h)).T
    current = weight.copy()
    code = np.empty(weight.shape, np.int8)
    for i, row in enumerate(factor):
        code[i] = np.clip(np.rint(current[i] / scale), -limit, limit)
        error = current[i] - code[i] * scale
        current[i:] -= np.outer(row[i:] / row[i], error)
    return code


def pack(model, bits=4, *, calibration=None):
    """Quantize each action separately. Optionally pass raw training feature rows.

    The model supplies prior, center, scale and weight arrays. Calibration
    spreads rounding errors into the remaining weights to preserve logits
    on these rows. Decoding needs neither the rows nor the original model.
    """
    if not 2 <= bits <= 8:
        raise ValueError("expected a width between 2 and 8 bits")
    weight = np.asarray(model["weight"], dtype=float)
    limit = (1 << (bits - 1)) - 1
    scale = np.abs(weight).max(axis=0) / limit
    scale[scale == 0] = 1
    if calibration is not None:
        calibration = (np.asarray(calibration, dtype=float) - model["center"]) / model[
            "scale"
        ]
        if calibration.ndim != 2 or calibration.shape[1] != len(weight):
            raise ValueError("expected a matrix of feature rows")
    code = _round(weight, limit, scale, calibration)
    rows = np.flatnonzero(np.any(code, axis=1))
    rows = rows.astype(np.uint16 if len(weight) <= 65536 else np.intp)
    # Store the low bits of each two's-complement code, padding only the tail.
    planes = np.unpackbits(code[rows].reshape(-1, 1).view(np.uint8), axis=1)
    return {
        "bits": bits,
        "payload": np.packbits(planes[:, -bits:]).tobytes(),
        "features": rows,
        "coeff": scale,
        "prior": model["prior"],
        "center": model["center"][rows],
        "scale": model["scale"][rows],
    }


def unpack(packed):
    """Expand to signed bytes once, before serving requests."""
    bits, rows, scale = packed["bits"], packed["features"], packed["coeff"]
    n = len(rows) * len(scale)
    data = np.frombuffer(packed["payload"], np.uint8)
    if len(data) != (n * bits + 7) // 8:
        raise ValueError("wrong payload length")
    planes = np.unpackbits(data, count=n * bits).reshape(n, bits).astype(int)
    code = planes @ (1 << np.arange(bits - 1, -1, -1))
    code -= planes[:, 0] * (1 << bits)
    state = {k: packed[k] for k in ("features", "coeff", "prior", "center", "scale")}
    state["code"] = code.astype(np.int8).reshape(len(rows), len(scale))
    return state


def logits(model, row):
    """Predict log weights from a full or unpacked model."""
    if "code" in model:
        x = (row[model["features"]] - model["center"]) / model["scale"]
        return model["prior"] + (x @ model["code"]) * model["coeff"]
    x = (row - model["center"]) / model["scale"]
    return model["prior"] + x @ model["weight"]
