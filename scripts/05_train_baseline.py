#!/usr/bin/env python
"""
Card 12: Train baseline HMM from supervised labels, decode val/test with your Viterbi,
and write metrics + a transition matrix image.

Outputs:
  tables/metrics_val.csv
  tables/metrics_test.csv
  tables/confusion_val.csv
  tables/confusion_test.csv
  figures/transition_matrix_baseline.png
"""
import sys, pathlib, argparse, os
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import CFG
from src.hmm_train import supervised_init, obs_logprob_sequence, ensure_stochastic
from src.viterbi import viterbi_log
from src.metrics import class_report
from src.plotting import heatmap

def load_splits(tables_dir="tables"):
    train = pd.read_csv(os.path.join(tables_dir, "train.csv"))
    val   = pd.read_csv(os.path.join(tables_dir, "val.csv"))
    test  = pd.read_csv(os.path.join(tables_dir, "test.csv"))
    return train, val, test

def to_seq_matrix(df: pd.DataFrame):
    drop_cols = {"y","label","source_file"}
    feat_cols = [c for c in df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feat_cols].to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=int)
    return X, y, feat_cols

def decode_and_report(X: np.ndarray, y_true: np.ndarray, params, labels_str, split_name: str, out_dir: str):
    obs_log = obs_logprob_sequence(X, params.means, params.covs)  # (T,N)
    eps = 1e-12
    log_A  = np.log(np.clip(ensure_stochastic(params.A), eps, 1.0))
    log_pi = np.log(np.clip(ensure_stochastic(params.pi), eps, 1.0))
    y_hat   = viterbi_log(obs_log, log_A, log_pi)

    # metrics
    df_metrics, cm = class_report(y_true, y_hat, labels=list(range(len(labels_str))))
    df_metrics.to_csv(os.path.join(out_dir, f"metrics_{split_name}.csv"), index=False)
    pd.DataFrame(cm, index=labels_str, columns=labels_str).to_csv(os.path.join(out_dir, f"confusion_{split_name}.csv"))

    print(f"{split_name}:")
    print(df_metrics.to_string(index=False))
    acc = (y_hat == y_true).mean() if len(y_true) else float("nan")
    print(f"{split_name} accuracy: {acc:.3f}")
    return acc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--figures", default="figures")
    args = ap.parse_args()

    pathlib.Path(args.figures).mkdir(parents=True, exist_ok=True)

    train, val, test = load_splits(args.tables)

    # Train (supervised)
    label_map = {s: i for i, s in enumerate(CFG["hmm"].states)}
    idx2label = [s for s in CFG["hmm"].states]

    params = supervised_init(train, label_map)

    # Save A heatmap (baseline)
    heatmap(params.A, xticklabels=idx2label, yticklabels=idx2label,
            title="Transition Matrix (baseline)", path=os.path.join(args.figures, "transition_matrix_baseline.png"))

    # Decode & metrics
    Xv, yv, _ = to_seq_matrix(val)
    Xt, yt, _ = to_seq_matrix(test)

    acc_val = decode_and_report(Xv, yv, params, idx2label, "val", args.tables)
    acc_tst = decode_and_report(Xt, yt, params, idx2label, "test", args.tables)

if __name__ == "__main__":
    main()
