"""Unique rank-slot assignment retained from the original Astra model."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign_ranks(predicted_ranks, top_k=5):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    values = np.asarray(predicted_ranks, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Predicted ranks must be a finite one-dimensional array")
    k = min(top_k, len(values))
    if k == 0:
        return {}
    costs = np.abs(values[:, None] - np.arange(1, k + 1)[None, :])
    rows, columns = linear_sum_assignment(costs)
    return {int(column + 1): int(row) for row, column in zip(rows, columns)}
