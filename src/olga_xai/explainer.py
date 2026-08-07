from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Array = np.ndarray


def _scalar_output(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(
            "OLGA expects the prediction function to return one scalar per explained instance"
        )
    return float(arr.reshape(-1)[0])


def olga_attributions(
    predict_fn: Callable[[Array], float], x: Array, epsilon: float = 1e-4
) -> Array:
    """Central/symmetric finite-difference attribution described by the OLGA equations."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    attrs = np.zeros_like(x)
    for i in range(x.size):
        plus = x.copy()
        plus[i] += epsilon
        minus = x.copy()
        minus[i] -= epsilon
        attrs[i] = (_scalar_output(predict_fn(plus)) - _scalar_output(predict_fn(minus))) / (
            2 * epsilon
        )
    return attrs


@dataclass(frozen=True)
class OLGA:
    predict_fn: Callable[[Array], float]
    epsilon: float = 1e-4

    def explain(self, x: Array) -> Array:
        return olga_attributions(self.predict_fn, x, self.epsilon)

    def explain_batch(self, x: Array) -> Array:
        matrix = np.asarray(x, dtype=float)
        if matrix.ndim != 2:
            raise ValueError("batch input must be 2-D")
        return np.vstack([self.explain(row) for row in matrix])
