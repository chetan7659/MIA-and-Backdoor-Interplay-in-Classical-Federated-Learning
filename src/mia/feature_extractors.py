# src/mia/feature_extractors.py
import numpy as np

def update_stats_vector(v: np.ndarray) -> dict:
    """
    Simple vector-level statistics useful for MIA analysis.
    """
    return {
        "l2_norm": float(np.linalg.norm(v)),
        "l1_norm": float(np.linalg.norm(v, ord=1)),
        "max_abs": float(np.max(np.abs(v))),
        "mean": float(np.mean(v)),
        "std": float(np.std(v)),
    }
