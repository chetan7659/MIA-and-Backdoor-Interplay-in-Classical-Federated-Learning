# src/mia/mia_engine.py
import numpy as np
import os
import json
from typing import Dict, Any, Callable

def l2_norm(v: np.ndarray) -> float:
    return float(np.linalg.norm(v))

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def compute_loss_on_sample(model, x: np.ndarray, y: np.ndarray) -> float:
    # model.loss_and_grad expects batch arrays
    loss, _, _ = model.loss_and_grad(x.reshape(1, -1), np.array([y]), reg=0.0)
    return float(loss)

def leave_one_out_signature(model_class,
                            global_params_vector: np.ndarray,
                            X: np.ndarray, y: np.ndarray,
                            target_idx: int,
                            local_train_fn: Callable,
                            local_train_kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safe analytical routine:
    - creates two local copies of the global model
    - runs local_train on (X, y) and on (X\{x*}, y\{y*})
    - returns feature metrics describing how the updates differ

    local_train_fn must accept (model, X, y, **local_train_kwargs) and return delta_vector
    """
    # Sanity
    n = X.shape[0]
    if target_idx < 0 or target_idx >= n:
        raise ValueError("target_idx out of range")

    # Model trained with the target present
    model_with = model_class(input_dim=X.shape[1], seed=0)
    model_with.set_params_vector(global_params_vector.copy())
    delta_with = local_train_fn(model_with, X.copy(), y.copy(), **local_train_kwargs)

    # Model trained without the target
    X_wo = np.delete(X, target_idx, axis=0)
    y_wo = np.delete(y, target_idx, axis=0)
    model_wo = model_class(input_dim=X.shape[1], seed=0)
    model_wo.set_params_vector(global_params_vector.copy())
    delta_wo = local_train_fn(model_wo, X_wo, y_wo, **local_train_kwargs)

    # signature: difference between deltas
    signature = delta_with - delta_wo
    l2_sig = l2_norm(signature)
    cos = cosine_similarity(delta_with, delta_wo)

    # loss on target before/after local training (use model copies)
    # compute loss on the single target sample using the global model and the model_with after training
    # Global loss
    global_model = model_class(input_dim=X.shape[1], seed=0)
    global_model.set_params_vector(global_params_vector.copy())
    x_star = X[target_idx]
    y_star = y[target_idx]
    loss_global = compute_loss_on_sample(global_model, x_star, y_star)
    # After local training (model_with)
    loss_after = compute_loss_on_sample(model_with, x_star, y_star)
    loss_drop = loss_global - loss_after

    return {
        "l2_signature": l2_sig,
        "cosine_delta": cos,
        "loss_global_on_target": float(loss_global),
        "loss_after_local_on_target": float(loss_after),
        "loss_drop_on_target": float(loss_drop),
        "delta_with_norm": float(l2_norm(delta_with)),
        "delta_without_norm": float(l2_norm(delta_wo)),
    }

def save_metrics(out_dir: str, filename: str, metrics: Dict):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    # Append-per-round safe saving: if file exists, load, append; otherwise create new
    if os.path.exists(path):
        try:
            with open(path, "r") as fh:
                data = json.load(fh)
        except Exception:
            data = []
    else:
        data = []
    data.append(metrics)
    with open(path, "w") as fh:
        json.dump(data, fh, indent=2)
