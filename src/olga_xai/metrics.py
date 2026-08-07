from __future__ import annotations

import numpy as np


def sparsity(attributions: np.ndarray, threshold: float = 1e-6) -> float:
    a = np.asarray(attributions)
    return float(np.mean(np.abs(a) <= threshold))


def sensitivity(
    explain_fn, x: np.ndarray, delta: float = 1e-3, trials: int = 8, seed: int = 0
) -> float:
    rng = np.random.default_rng(seed)
    base = np.asarray(explain_fn(x), dtype=float)
    values = []
    for _ in range(trials):
        perturbed = np.asarray(x, dtype=float) + rng.normal(scale=delta, size=np.asarray(x).shape)
        values.append(float(np.linalg.norm(base - np.asarray(explain_fn(perturbed), dtype=float))))
    return max(values, default=0.0)


def finite_difference_infidelity(
    predict_fn,
    x: np.ndarray,
    attrs: np.ndarray,
    delta: float = 1e-3,
    trials: int = 32,
    seed: int = 0,
) -> float:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    attrs = np.asarray(attrs, dtype=float)
    base = float(np.asarray(predict_fn(x)).reshape(-1)[0])
    errors = []
    for _ in range(trials):
        perturb = rng.normal(scale=delta, size=x.shape)
        actual = float(np.asarray(predict_fn(x - perturb)).reshape(-1)[0])
        predicted_change = float(np.dot(attrs, perturb))
        errors.append((predicted_change - (base - actual)) ** 2)
    return float(np.mean(errors))
