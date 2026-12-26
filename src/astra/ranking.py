"""Unique rank-slot assignment retained from the original Astra model."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def assign_ranks(predicted_ranks, top_k=5, method="hungarian", current_ranks=None):
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    values = np.asarray(predicted_ranks, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Predicted ranks must be a finite one-dimensional array")
    if method not in {"hungarian", "ordered"}:
        raise ValueError("Unknown rank assignment method")
    k = min(top_k, len(values))
    if k == 0:
        return {}
    if method == "ordered":
        ties = np.arange(len(values)) if current_ranks is None else np.asarray(current_ranks)
        if ties.shape != values.shape or not np.isfinite(ties).all():
            raise ValueError("One finite tie-break rank is required per prediction")
        ordered = np.lexsort((ties, values))[:k]
        return {slot: int(index) for slot, index in enumerate(ordered, 1)}
    costs = np.abs(values[:, None] - np.arange(1, k + 1)[None, :])
    rows, columns = linear_sum_assignment(costs)
    return {int(column + 1): int(row) for row, column in zip(rows, columns)}
