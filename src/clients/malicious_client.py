# src/clients/malicious_client.py
import numpy as np
from typing import Optional
from src.clients.honest_client import local_train
from src.backdoor_sim.update_tampering import tamper_update

def local_train_malicious(model, X, y, tamper_mode: str = "scale", tamper_kwargs: Optional[dict] = None, **local_train_kwargs):
    """
    Train locally exactly like an honest client (same signature), then tamper the returned delta.
    tamper_mode & tamper_kwargs are forwarded to the tampering API.
    Returns: tampered delta_vector
    """
    if tamper_kwargs is None:
        tamper_kwargs = {}
    # get honest delta
    delta = local_train(model, X, y, **local_train_kwargs)
    # tamper
    tampered = tamper_update(delta, mode=tamper_mode, rng_seed=local_train_kwargs.get("seed", 0), **tamper_kwargs)
    return tampered
