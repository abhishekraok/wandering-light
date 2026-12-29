"""Fit action prices from feature vectors and counts in successful paths."""

import numpy as np


def _preconditioner(eigenvalues, p, regularization):
    """Invert each initial Hessian block in the feature eigenbasis.

    For a feature eigenvalue s, the block is λ I + s (diag(p) - p pᵀ).
    Use a rank-one correction to the diagonal inverse. The correction
    matters even for a long-tailed vocabulary with many rare actions.
    """
    s = eigenvalues[:, None].clip(0)
    inv = 1 / (regularization + s * p)
    z = inv * p
    scale = s / (1 - s * (z @ p)[:, None])

    def apply(g):
        return inv * g + (scale * np.sum(g * z, axis=1, keepdims=True)) * z

    return apply


def fit_weights(x, y, prior, regularization, *, steps=40):
    """Multinomial logistic regression with fixed log priors and L2 penalty.

    Rows of x are standardized requests. Rows of y count each action in
    the answer. Use nonlinear conjugate gradients with the curvature at
    zero as a fixed preconditioner. One change of basis in feature space
    keeps each subsequent application linear in the size of the weights.
    """
    if regularization <= 0:
        raise ValueError("preconditioned fitting needs positive regularization")
    mass = y.sum(1, keepdims=True)
    eigenvalues, basis = np.linalg.eigh((x.T * mass.T) @ x)
    precondition = _preconditioner(eigenvalues, np.exp(prior), regularization)
    x = x @ basis

    def evaluate(logits, weights):
        t = logits - logits.max(1, keepdims=True)
        e = np.exp(t)
        z = e.sum(1, keepdims=True)
        loss = np.sum(mass * np.log(z)) - np.sum(t * y)
        return loss + 0.5 * regularization * np.sum(weights * weights), e / z

    w = np.zeros((x.shape[1], y.shape[1]))
    logits = np.broadcast_to(prior, y.shape).copy()
    loss, probs = evaluate(logits, w)
    previous = direction = None
    for _ in range(steps):
        grad = x.T @ (mass * probs - y) + regularization * w
        if (grad * grad).sum() <= 1e-12:
            break
        z = precondition(grad)
        # Polak–Ribière+ with a restart whenever the direction climbs.
        if previous is None:
            direction = -z
        else:
            old_grad, old_z = previous
            beta = max(0, np.sum(grad * (z - old_z)) / np.sum(old_grad * old_z))
            direction = beta * direction - z
            if np.sum(direction * grad) >= 0:
                direction = -z
        previous = grad, z

        # The directional curvature is a sum of categorical variances.
        # Reuse the change in logits for every trial of the step length.
        slope = np.sum(direction * grad)
        delta = x @ direction
        centered = delta - np.sum(probs * delta, axis=1, keepdims=True)
        curvature = np.sum((mass * probs) * (centered * centered))
        curvature += regularization * np.sum(direction * direction)
        step = -slope / curvature
        for _trial in range(48):
            candidate = w + step * direction
            scores = logits + step * delta
            value, p = evaluate(scores, candidate)
            if value <= loss + 1e-4 * step * slope + 1e-13 * abs(loss):
                w, logits, loss, probs = candidate, scores, value, p
                break
            step *= 0.5
        else:
            raise ArithmeticError("price fitting failed to find a descent step")
    return basis @ w
