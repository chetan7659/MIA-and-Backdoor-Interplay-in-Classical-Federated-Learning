# src/server/aggregation.py
import numpy as np

def fedavg(updates, weights=None):
    if len(updates) == 0:
        raise ValueError("No updates provided")
    stacked = np.stack(updates, axis=0)
    if weights is None:
        return np.mean(stacked, axis=0)
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    return np.sum(stacked * w[:, None], axis=0)

# ---------------------------------------------------------------------

def trimmed_mean(updates, trim_ratio=0.1):
    """
    Coordinate-wise trimmed mean.
    Removes highest and lowest trim_ratio fraction of values per coordinate.
    """
    U = np.stack(updates, axis=0)
    n = U.shape[0]
    k = int(trim_ratio * n)
    sorted_vals = np.sort(U, axis=0)
    trimmed = sorted_vals[k:n-k, :] if (n - 2 * k) > 0 else sorted_vals
    return np.mean(trimmed, axis=0)

# ---------------------------------------------------------------------

def coordinate_median(updates):
    """Coordinate-wise median."""
    U = np.stack(updates, axis=0)
    return np.median(U, axis=0)

# ---------------------------------------------------------------------

def krum(updates, f=1):
    """
    Simplified KRUM:
    - For each client update, compute sum of squared distances to closest (n - f - 2) updates.
    - Pick the update with smallest score.
    """
    U = np.stack(updates, axis=0)
    n = U.shape[0]
    scores = []
    for i in range(n):
        dists = np.sum((U - U[i]) ** 2, axis=1)
        nearest = np.sort(dists)[1:n - f - 1]  # skip itself
        scores.append(np.sum(nearest))
    winner = np.argmin(scores)
    return U[winner]

# ---------------------------------------------------------------------

def apply_norm_clipping(update, max_norm=1.0):
    norm = np.linalg.norm(update)
    if norm > max_norm:
        return update * (max_norm / norm)
    return update
