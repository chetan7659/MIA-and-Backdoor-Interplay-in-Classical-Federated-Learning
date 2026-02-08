# src/main.py
import os
import argparse
import json
import numpy as np

from src.models.logistic_regression import LogisticRegressionNumPy
from src.clients.dataset_loader import make_partitioned_data
from src.clients.honest_client import local_train
from src.clients.malicious_client import local_train_malicious

from src.server.aggregation import (
    fedavg,
    trimmed_mean,
    coordinate_median,
    krum,
    apply_norm_clipping
)

from src.server.defenses import detect_anomaly, clip_update

from src.mia.mia_engine import leave_one_out_signature, save_metrics
from src.mia.feature_extractors import update_stats_vector

# Output directories
ROOT = os.path.dirname(__file__)
RESULTS_DIR = os.path.join(ROOT, "..", "results")
MIA_OUT_DIR = os.path.join(ROOT, "..", "results", "metrics")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MIA_OUT_DIR, exist_ok=True)


def _to_py(obj):
    """Convert numpy scalars/arrays to JSON-safe Python types."""
    if isinstance(obj, dict):
        return {str(k): _to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_py(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def run_federated(
        num_rounds=20,
        num_clients=10,
        clients_per_round=5,
        samples_per_client=200,
        local_epochs=1,
        lr=0.1,
        batch_size=32,
        n_features=20,
        non_iid=False,
        seed=0,
        mia_client=None,
        mia_idx=None,
        malicious_clients=None,
        malper_mode="scale",
        tamper_scale=10.0,
        tamper_noise=1.0,
        tamper_spike_fraction=0.01,
        tamper_spike_magnitude=10.0,
        tamper_start_frac=0.0,
        tamper_end_frac=0.1,
        tamper_replacement_value=0.0
):

    rng = np.random.RandomState(seed)

    partitions = make_partitioned_data(
        num_clients=num_clients,
        samples_per_client=samples_per_client,
        n_features=n_features,
        non_iid=non_iid,
        seed=seed
    )

    model = LogisticRegressionNumPy(input_dim=n_features, seed=seed)

    history = {"round": [], "global_loss": [], "global_acc": []}
    mia_log = []

    for r in range(num_rounds):

        chosen = rng.choice(num_clients, size=clients_per_round, replace=False)
        updates = []
        client_sizes = []
        per_client_stats = {}

        for c in chosen:

            local_model = LogisticRegressionNumPy(input_dim=n_features, seed=seed + 12345)
            local_model.set_params_vector(model.get_params_vector())

            data = partitions[c]
            local_kwargs = dict(
                local_epochs=local_epochs,
                batch_size=batch_size,
                lr=lr,
                reg=0.0,
                seed=seed + int(c)
            )

            # honest vs malicious client
            if malicious_clients is not None and c in malicious_clients:
                tamper_kwargs = {
                    "factor": tamper_scale,
                    "sigma": tamper_noise,
                    "spike_fraction": tamper_spike_fraction,
                    "spike_magnitude": tamper_spike_magnitude,
                    "start_frac": tamper_start_frac,
                    "end_frac": tamper_end_frac,
                    "replacement_value": tamper_replacement_value
                }
                delta = local_train_malicious(
                    local_model, data["X"], data["y"],
                    tamper_mode=malper_mode,
                    tamper_kwargs=tamper_kwargs,
                    **local_kwargs
                )
                role = "malicious"
            else:
                delta = local_train(local_model, data["X"], data["y"], **local_kwargs)
                role = "honest"

            updates.append(delta)
            client_sizes.append(len(data["X"]))

            stats = update_stats_vector(delta)
            stats = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v for k, v in stats.items()}
            stats["role"] = role
            per_client_stats[int(c)] = stats

        # ============================================================
        # STEP 4: DEFENSES + ROBUST AGGREGATION
        # ============================================================

        # --- anomaly detection ---
        filtered_updates = []
        filtered_weights = []

        for u, w in zip(updates, client_sizes):
            if detect_anomaly(u, updates, threshold=3.0):
                print("    [Defense] Anomaly detected: update skipped")
                continue
            filtered_updates.append(u)
            filtered_weights.append(w)

        if len(filtered_updates) == 0:
            filtered_updates = updates
            filtered_weights = client_sizes

        # --- norm clipping ---
        clipped_updates = [clip_update(u, max_norm=5.0) for u in filtered_updates]

        # --- choose aggregation ---
        agg_mode = "trimmed_mean"   # you can change this to "fedavg", "median", "krum"
        if agg_mode == "fedavg":
            agg_update = fedavg(clipped_updates, weights=filtered_weights)
        elif agg_mode == "trimmed_mean":
            agg_update = trimmed_mean(clipped_updates, trim_ratio=0.1)
        elif agg_mode == "median":
            agg_update = coordinate_median(clipped_updates)
        elif agg_mode == "krum":
            agg_update = krum(clipped_updates, f=1)
        else:
            agg_update = fedavg(clipped_updates, weights=filtered_weights)

        # ============================================================

        # Apply update
        new_params = model.get_params_vector() + agg_update
        model.set_params_vector(new_params)

        # Quick evaluation
        X_all = np.vstack([partitions[i]["X"] for i in range(num_clients)])
        y_all = np.hstack([partitions[i]["y"] for i in range(num_clients)])

        eval_idx = rng.choice(len(X_all), size=min(1000, len(X_all)), replace=False)
        X_eval = X_all[eval_idx]
        y_eval = y_all[eval_idx]

        probs = model.predict_proba(X_eval)
        preds = (probs >= 0.5).astype(int)
        acc = float(np.mean(preds == y_eval))
        loss, _, _ = model.loss_and_grad(X_eval, y_eval, reg=0.0)

        history["round"].append(int(r))
        history["global_loss"].append(float(loss))
        history["global_acc"].append(float(acc))

        print(f"[Round {r:03d}] clients={list(map(int, chosen))} acc={acc:.4f} loss={loss:.4f}")

        # ============================================================
        # MIA (optional, safe)
        # ============================================================

        if mia_client is not None and mia_idx is not None and int(mia_client) in list(map(int, chosen)):
            client_data = partitions[int(mia_client)]

            metrics = leave_one_out_signature(
                model_class=LogisticRegressionNumPy,
                global_params_vector=model.get_params_vector().copy(),
                X=client_data["X"],
                y=client_data["y"],
                target_idx=int(mia_idx),
                local_train_fn=local_train,
                local_train_kwargs=local_kwargs
            )

            safe_stats = {
                int(k): {kk: _to_py(vv) for kk, vv in v.items()}
                for k, v in per_client_stats.items()
            }

            metrics.update({
                "round": int(r),
                "client": int(mia_client),
                "target_idx": int(mia_idx),
                "chosen_clients": [int(x) for x in chosen],
                "per_client_update_stats": safe_stats
            })

            metrics = {k: _to_py(v) for k, v in metrics.items()}
            save_metrics(MIA_OUT_DIR, "mia_metrics.json", metrics)
            mia_log.append(metrics)

            print(f"  [MIA] r={r} client={mia_client} idx={mia_idx} "
                  f"l2_sig={metrics.get('l2_signature',0):.6f} "
                  f"cos={metrics.get('cosine_delta',0):.4f} "
                  f"loss_drop={metrics.get('loss_drop_on_target',0):.6f}")

    return model, history, mia_log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # FL params
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--clients", type=int, default=10)
    parser.add_argument("--clients_per_round", type=int, default=5)
    parser.add_argument("--samples_per_client", type=int, default=200)
    parser.add_argument("--local_epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--n_features", type=int, default=20)
    parser.add_argument("--non_iid", action="store_true")

    # MIA params
    parser.add_argument("--mia_client", type=int, default=None)
    parser.add_argument("--mia_idx", type=int, default=None)

    # Malicious client params
    parser.add_argument("--malicious_clients", type=str, default="")
    parser.add_argument("--malper_mode", type=str, default="scale")
    parser.add_argument("--tamper_scale", type=float, default=10.0)
    parser.add_argument("--tamper_noise", type=float, default=1.0)
    parser.add_argument("--tamper_spike_fraction", type=float, default=0.01)
    parser.add_argument("--tamper_spike_magnitude", type=float, default=10.0)
    parser.add_argument("--tamper_start_frac", type=float, default=0.0)
    parser.add_argument("--tamper_end_frac", type=float, default=0.1)
    parser.add_argument("--tamper_replacement_value", type=float, default=0.0)

    args = parser.parse_args()

    if args.malicious_clients.strip():
        malicious_clients = [int(x) for x in args.malicious_clients.split(",")]
    else:
        malicious_clients = None

    model, history, mia_log = run_federated(
        num_rounds=args.rounds,
        num_clients=args.clients,
        clients_per_round=args.clients_per_round,
        samples_per_client=args.samples_per_client,
        local_epochs=args.local_epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        n_features=args.n_features,
        non_iid=args.non_iid,
        seed=0,

        mia_client=args.mia_client,
        mia_idx=args.mia_idx,

        malicious_clients=malicious_clients,
        malper_mode=args.malper_mode,
        tamper_scale=args.tamper_scale,
        tamper_noise=args.tamper_noise,
        tamper_spike_fraction=args.tamper_spike_fraction,
        tamper_spike_magnitude=args.tamper_spike_magnitude,
        tamper_start_frac=args.tamper_start_frac,
        tamper_end_frac=args.tamper_end_frac,
        tamper_replacement_value=args.tamper_replacement_value
    )

    out_path = os.path.join(MIA_OUT_DIR, "run_history.json")
    with open(out_path, "w") as fh:
        json.dump(_to_py(history), fh, indent=2)

    print("Done. History saved to", out_path)
