# src/server/evaluation.py
import os
import json
import numpy as np
from typing import List, Dict

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

def save_history_csv(history: Dict, filename: str = "history.csv"):
    """
    history: dict with keys 'round', 'global_loss', 'global_acc' (lists)
    """
    import csv
    out_path = os.path.join(METRICS_DIR, filename)
    rounds = history.get("round", list(range(len(history.get("global_loss", [])))))
    with open(out_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["round", "global_loss", "global_acc"])
        for r, loss, acc in zip(rounds, history.get("global_loss", []), history.get("global_acc", [])):
            writer.writerow([r, loss, acc])
    return out_path

def save_mia_json(mia_metrics: List[Dict], filename="mia_metrics_saved.json"):
    out_path = os.path.join(METRICS_DIR, filename)
    with open(out_path, "w") as fh:
        json.dump(mia_metrics, fh, indent=2)
    return out_path

def summarize_update_norms(per_round_per_client_stats: List[Dict], malicious_clients: List[int] = None):
    """
    per_round_per_client_stats: list where each element is dict(client_id -> stats dict with 'l2_norm', 'role' etc)
    Returns a dict with arrays for average honest norm, average malicious norm per round.
    """
    honest_avg = []
    mal_avg = []
    rounds = []
    for r, stats in enumerate(per_round_per_client_stats):
        rounds.append(r)
        honest_norms = []
        mal_norms = []
        for cid, s in stats.items():
            # ensure numeric
            norm = float(s.get("l2_norm", 0.0))
            role = s.get("role", "honest")
            if role == "malicious" or (malicious_clients and int(cid) in malicious_clients):
                mal_norms.append(norm)
            else:
                honest_norms.append(norm)
        honest_avg.append(float(np.mean(honest_norms)) if len(honest_norms) else 0.0)
        mal_avg.append(float(np.mean(mal_norms)) if len(mal_norms) else 0.0)
    return {"rounds": rounds, "honest_avg": honest_avg, "malicious_avg": mal_avg}

def save_norms_csv(norms_summary: Dict, filename="update_norms.csv"):
    import csv
    out = os.path.join(METRICS_DIR, filename)
    with open(out, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["round", "honest_avg_norm", "malicious_avg_norm"])
        for r, h, m in zip(norms_summary["rounds"], norms_summary["honest_avg"], norms_summary["malicious_avg"]):
            writer.writerow([r, h, m])
    return out
