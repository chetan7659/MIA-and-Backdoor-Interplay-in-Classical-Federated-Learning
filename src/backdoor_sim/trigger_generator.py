# src/backdoor_sim/trigger_generator.py
import numpy as np

def apply_simple_trigger(sample: np.ndarray, magnitude: float = 1.0, feature_idx: int = 0) -> np.ndarray:
    """
    Deterministic, safe trigger for synthetic experiments.
    E.g., set a particular feature to a large value so it's detectable in analysis.
    This is *only* for simulation and visualization; not a real backdoor payload.
    """
    out = sample.copy()
    if feature_idx < 0 or feature_idx >= out.shape[0]:
        # clamp
        feature_idx = 0
    out[feature_idx] = out[feature_idx] + float(magnitude)
    return out
