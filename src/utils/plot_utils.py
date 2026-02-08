# src/utils/plot_utils.py
import os
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

def plot_training_history(history: dict, out_name: str = "training_history.png"):
    rounds = history.get("round", list(range(len(history.get("global_loss", [])))))
    loss = history.get("global_loss", [])
    acc = history.get("global_acc", [])

    fig, ax1 = plt.subplots()
    ax1.plot(rounds, loss)
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Loss")
    ax1.set_title("Training Loss and Accuracy by Round")
    ax2 = ax1.twinx()
    ax2.plot(rounds, acc)
    ax2.set_ylabel("Accuracy")
    out_path = os.path.join(PLOTS_DIR, out_name)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

def plot_mia_metric(mia_metrics: list, metric_key: str = "l2_signature", out_name: str = "mia_l2_signature.png"):
    """
    mia_metrics: list of dicts, each must include 'round' and metric_key.
    """
    rounds = [int(m.get("round", i)) for i, m in enumerate(mia_metrics)]
    vals = [float(m.get(metric_key, 0.0)) for m in mia_metrics]
    fig, ax = plt.subplots()
    ax.plot(rounds, vals)
    ax.set_xlabel("Round")
    ax.set_ylabel(metric_key)
    ax.set_title(f"MIA metric: {metric_key} over rounds")
    out_path = os.path.join(PLOTS_DIR, out_name)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path

def plot_update_norms(norms_summary: dict, out_name: str = "update_norms.png"):
    rounds = norms_summary.get("rounds", [])
    honest = norms_summary.get("honest_avg", [])
    mal = norms_summary.get("malicious_avg", [])
    fig, ax = plt.subplots()
    ax.plot(rounds, honest, label="honest")
    ax.plot(rounds, mal, label="malicious")
    ax.set_xlabel("Round")
    ax.set_ylabel("Average L2 norm")
    ax.set_title("Average update norms: honest vs malicious")
    ax.legend()
    out_path = os.path.join(PLOTS_DIR, out_name)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path
