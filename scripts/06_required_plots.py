#!/usr/bin/env python
"""
Card 13: Required plots for the baseline model.

Generates:
- figures/decoded_timeline_baseline.png
- figures/confusion_val.png
- figures/confusion_test.png
(transition_matrix_baseline.png already created by 05_train_baseline.py)
"""
import sys, pathlib, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import CFG
from src.hmm_train import supervised_init, obs_logprob_sequence, ensure_stochastic
from src.viterbi import viterbi_log
from src.plotting import heatmap

def load_splits(tables_dir="tables"):
    train = pd.read_csv(os.path.join(tables_dir, "train.csv"))
    val   = pd.read_csv(os.path.join(tables_dir, "val.csv"))
    test  = pd.read_csv(os.path.join(tables_dir, "test.csv"))
    return train, val, test

def feature_cols(df):
    drop = {"y","label","source_file"}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]

def choose_longest_file(df):
    counts = df.groupby("source_file").size().sort_values(ascending=False)
    return counts.index[0]

def plot_timeline(y_true, y_pred, labels_str, path, title):
    t = np.arange(len(y_true))
    plt.figure(figsize=(10, 3))
    plt.plot(t, y_true, drawstyle="steps-post", label="True")
    plt.plot(t, y_pred, drawstyle="steps-post", alpha=0.85, label="Pred")
    plt.yticks(np.arange(len(labels_str)), labels_str)
    plt.xlabel("Window index")
    plt.title(title)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def render_confusion(csv_path, labels_str, out_path, title):
    cm = pd.read_csv(csv_path, index_col=0).values
    heatmap(cm, xticklabels=labels_str, yticklabels=labels_str, title=title, path=out_path)

def main():
    tables = "tables"; figs = "figures"
    pathlib.Path(figs).mkdir(parents=True, exist_ok=True)

    train, _, test = load_splits(tables)
    labels_str = list(CFG["hmm"].states)

    # Train params (supervised baseline)
    params = supervised_init(train, {s:i for i,s in enumerate(labels_str)})

    # Decode one representative test file (longest)
    cols = feature_cols(test)
    fname = choose_longest_file(test)
    seg = test[test["source_file"] == fname].reset_index(drop=True)

    X = seg[cols].to_numpy()
    y_true = seg["y"].to_numpy()

    eps = 1e-12
    obs_log = obs_logprob_sequence(X, params.means, params.covs)
    y_pred = viterbi_log(
        obs_log,
        np.log(np.clip(ensure_stochastic(params.A), eps, 1.0)),
        np.log(np.clip(ensure_stochastic(params.pi), eps, 1.0)),
    )

    plot_timeline(
        y_true, y_pred, labels_str,
        os.path.join(figs, "decoded_timeline_baseline.png"),
        f"Decoded vs True — {fname}"
    )

    # Confusion heatmaps from CSVs created by 05_train_baseline.py
    render_confusion(os.path.join(tables, "confusion_val.csv"),  labels_str,
                     os.path.join(figs, "confusion_val.png"),  "Confusion Matrix (Val)")
    render_confusion(os.path.join(tables, "confusion_test.csv"), labels_str,
                     os.path.join(figs, "confusion_test.png"), "Confusion Matrix (Test)")

    print("✓ Wrote figures/decoded_timeline_baseline.png")
    print("✓ Wrote figures/confusion_val.png and figures/confusion_test.png")

if __name__ == "__main__":
    main()
