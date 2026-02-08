# src/server/defenses.py
import numpy as np

def clip_update(update, max_norm=1.0):
    norm = np.linalg.norm(update)
    if norm > max_norm:
        return update * (max_norm / norm)
    return update

def detect_anomaly(update, all_updates, threshold=3.0):
    """
    Detect whether update is an outlier via Z-score of L2 norm.
    Returns True if suspicious.
    """
    norms = np.array([np.linalg.norm(u) for u in all_updates])
    mean = norms.mean()
    std = norms.std() + 1e-12
    z = (np.linalg.norm(update) - mean) / std
    return abs(z) > threshold
