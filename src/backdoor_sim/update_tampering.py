# src/backdoor_sim/update_tampering.py
import numpy as np
from typing import Dict, Any

def scale_update(update: np.ndarray, factor: float) -> np.ndarray:
    return update * float(factor)

def add_gaussian_noise(update: np.ndarray, sigma: float, rng: np.random.RandomState = None) -> np.ndarray:
    if rng is None:
        rng = np.random.RandomState(0)
    noise = rng.normal(loc=0.0, scale=float(sigma), size=update.shape)
    return update + noise

def sparse_spike(update: np.ndarray, spike_fraction: float, spike_magnitude: float, rng: np.random.RandomState = None) -> np.ndarray:
    """
    Add large spikes to a small fraction of coordinates.
    """
    if rng is None:
        rng = np.random.RandomState(0)
    out = update.copy()
    d = out.shape[0]
    k = max(1, int(np.round(spike_fraction * d)))
    idxs = rng.choice(d, size=k, replace=False)
    out[idxs] += rng.normal(loc=0.0, scale=1.0, size=k) * float(spike_magnitude)
    return out

def replace_segment(update: np.ndarray, start_frac: float, end_frac: float, replacement_value: float) -> np.ndarray:
    """
    Replace a contiguous parameter segment (by fraction of vector) with a constant or scaled value.
    """
    out = update.copy()
    d = out.shape[0]
    s = int(d * float(start_frac))
    e = int(d * float(end_frac))
    if s < 0: s = 0
    if e > d: e = d
    if s >= e:
        return out
    out[s:e] = replacement_value
    return out

def tamper_update(update: np.ndarray, mode: str = "scale", rng_seed: int = 0, **kwargs) -> np.ndarray:
    """
    Generic tampering API. Modes:
      - "scale": multiply update by kwargs["factor"]
      - "noise": add Gaussian noise with kwargs["sigma"]
      - "spike": add sparse spikes (kwargs: spike_fraction, spike_magnitude)
      - "replace": replace segment (kwargs: start_frac, end_frac, replacement_value)
      - "combo": apply scale -> noise -> spike in that order
    Returns a new tampered update (does not modify input in-place).
    """
    rng = np.random.RandomState(rng_seed)
    mode = mode.lower()
    out = update.copy()
    if mode == "scale":
        factor = kwargs.get("factor", 10.0)
        out = scale_update(out, factor)
    elif mode == "noise":
        sigma = kwargs.get("sigma", 1.0)
        out = add_gaussian_noise(out, sigma=sigma, rng=rng)
    elif mode == "spike":
        spike_fraction = kwargs.get("spike_fraction", 0.01)
        spike_magnitude = kwargs.get("spike_magnitude", 10.0)
        out = sparse_spike(out, spike_fraction=spike_fraction, spike_magnitude=spike_magnitude, rng=rng)
    elif mode == "replace":
        start_frac = kwargs.get("start_frac", 0.0)
        end_frac = kwargs.get("end_frac", 0.1)
        replacement_value = kwargs.get("replacement_value", 0.0)
        out = replace_segment(out, start_frac=start_frac, end_frac=end_frac, replacement_value=replacement_value)
    elif mode == "combo":
        # scale then noise then spike
        factor = kwargs.get("factor", 5.0)
        sigma = kwargs.get("sigma", 0.5)
        spike_fraction = kwargs.get("spike_fraction", 0.005)
        spike_magnitude = kwargs.get("spike_magnitude", 8.0)
        out = scale_update(out, factor)
        out = add_gaussian_noise(out, sigma=sigma, rng=rng)
        out = sparse_spike(out, spike_fraction=spike_fraction, spike_magnitude=spike_magnitude, rng=rng)
    else:
        # unknown mode — return original (safe fallback)
        pass
    return out
