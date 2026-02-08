# src/analysis/run_analysis.py
import os
import json
from src.server.evaluation import save_history_csv, save_mia_json, summarize_update_norms, save_norms_csv
from src.utils.plot_utils import plot_training_history, plot_mia_metric, plot_update_norms

# Path to the PDF you uploaded earlier (useful for report bundling)
REPORT_PDF_PATH = "/mnt/data/Federated Learning (FL) Overview.pdf"

# Compute project root reliably and metrics directory
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
METRICS_DIR = os.path.join(ROOT, "results", "metrics")

def load_json_safe(path):
    with open(path, "r") as fh:
        return json.load(fh)

def run_all_analysis(history_path=None, mia_path=None, malicious_clients=None):
    if history_path is None:
        history_path = os.path.join(METRICS_DIR, "run_history.json")
    if mia_path is None:
        mia_path = os.path.join(METRICS_DIR, "mia_metrics.json")

    if not os.path.exists(history_path):
        raise FileNotFoundError(f"History not found: {history_path}")
    history = load_json_safe(history_path)

    # save CSV of training history
    hist_csv = save_history_csv(history, filename="history_from_analysis.csv")
    print("Saved training history CSV to", hist_csv)

    # plot training history
    ph = plot_training_history(history, out_name="training_history.png")
    print("Saved training history plot to", ph)

    # load MIA metrics if exist
    if os.path.exists(mia_path):
        mia = load_json_safe(mia_path)
        # optionally re-save a cleaned copy
        save_mia_json(mia, filename="mia_metrics_clean.json")
        print("Saved cleaned MIA JSON.")

        # plot L2 signature curve
        p1 = plot_mia_metric(mia, metric_key="l2_signature", out_name="mia_l2_signature.png")
        print("Saved MIA L2 signature plot to", p1)

        # plot cosine delta
        p2 = plot_mia_metric(mia, metric_key="cosine_delta", out_name="mia_cosine_delta.png")
        print("Saved MIA cosine plot to", p2)

        # construct per-round per-client stats list for norms summary
        per_round_stats = []
        # build a mapping round -> stats (if duplicate rounds, last wins)
        round_map = {}
        for rec in mia:
            r = int(rec.get("round", -1))
            stats = rec.get("per_client_update_stats", {})
            # keys may be strings: convert to int->dict
            try:
                parsed = {int(k): v for k, v in stats.items()}
            except Exception:
                parsed = {}
            round_map[r] = parsed
        # form ordered list
        max_round = max(round_map.keys()) if round_map else -1
        for r in range(max_round + 1):
            per_round_stats.append(round_map.get(r, {}))

        norms_summary = summarize_update_norms(per_round_stats, malicious_clients=malicious_clients)
        save_norms_csv(norms_summary, filename="norms_summary.csv")
        p3 = plot_update_norms(norms_summary, out_name="update_norms.png")
        print("Saved update norms plot to", p3)
    else:
        print("No MIA metrics found at", mia_path)

    # finally return paths for convenience
    return {
        "history_csv": hist_csv,
        "training_plot": ph if 'ph' in locals() else None,
        "mia_plots": [p1, p2] if 'p1' in locals() and 'p2' in locals() else None,
        "norms_plot": p3 if 'p3' in locals() else None,
        "report_pdf": REPORT_PDF_PATH
    }

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=str, default=None)
    parser.add_argument("--mia", type=str, default=None)
    parser.add_argument("--malicious_clients", type=str, default="")
    args = parser.parse_args()
    if args.malicious_clients.strip():
        mal = [int(x) for x in args.malicious_clients.split(",")]
    else:
        mal = None
    outputs = run_all_analysis(history_path=args.history, mia_path=args.mia, malicious_clients=mal)
    print("Analysis outputs:", outputs)
