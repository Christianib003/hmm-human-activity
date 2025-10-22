#!/usr/bin/env python
"""
Card 14: Baum–Welch (EM) refinement using hmmlearn.GaussianHMM (diag covars).

Outputs:
  figures/em_loglikelihood.png
  figures/transition_matrix_em.png
  tables/metrics_val_em.csv
  tables/metrics_test_em.csv
  tables/confusion_val_em.csv
  tables/confusion_test_em.csv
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
from src.metrics import class_report
from src.plotting import heatmap
from hmmlearn.hmm import GaussianHMM

def load_splits(tables="tables"):
    train = pd.read_csv(os.path.join(tables, "train.csv"))
    val   = pd.read_csv(os.path.join(tables, "val.csv"))
    test  = pd.read_csv(os.path.join(tables, "test.csv"))
    return train, val, test

def feat_cols(df):
    drop = {"y","label","source_file"}
    return [c for c in df.columns if c not in drop and pd.api.types.is_numeric_dtype(df[c])]

def sequence_lengths(df):
    # lengths per source_file preserve temporal boundaries for HMM training
    return df.groupby("source_file").size().tolist()

def decode_and_report(X, y_true, means, covs, A, pi, labels_str, split_name, out_dir):
    eps = 1e-12
    obs_log = obs_logprob_sequence(X, means, covs)
    y_hat = viterbi_log(
        obs_log,
        np.log(np.clip(ensure_stochastic(A), eps, 1.0)),
        np.log(np.clip(ensure_stochastic(pi), eps, 1.0)),
    )
    df_metrics, cm = class_report(y_true, y_hat, labels=list(range(len(labels_str))))
    df_metrics.to_csv(os.path.join(out_dir, f"metrics_{split_name}_em.csv"), index=False)
    pd.DataFrame(cm, index=labels_str, columns=labels_str).to_csv(os.path.join(out_dir, f"confusion_{split_name}_em.csv"))
    acc = (y_hat == y_true).mean() if len(y_true) else float("nan")
    print(f"{split_name} (EM) accuracy: {acc:.3f}")
    return acc

def main():
    tables, figs = "tables", "figures"
    pathlib.Path(figs).mkdir(parents=True, exist_ok=True)

    train, val, test = load_splits(tables)
    labels_str = list(CFG["hmm"].states)
    N = len(labels_str)

    # Supervised init for starting params
    params = supervised_init(train, {s:i for i,s in enumerate(labels_str)})
    cols = feat_cols(train)

    Xtr = train[cols].to_numpy()
    lengths = sequence_lengths(train)

    # Build HMM with our init; keep diag covariance; disable auto-init
    hmm = GaussianHMM(
        n_components=N,
        covariance_type="diag",
        n_iter=CFG["hmm"].em_max_iter,
        tol=1e-3,
        verbose=False,
        random_state=CFG["hmm"].random_seed,
        init_params="",      # don't overwrite our inits
        params="mc",         # <- update only means (m) and covars (c); keep startprob (s) & transmat (t) fixed
    )


    # Initialize from supervised params (with tiny eps to avoid zeros)
    eps = 1e-12
    hmm.startprob_ = np.clip(ensure_stochastic(params.pi), eps, 1.0)
    hmm.startprob_ /= hmm.startprob_.sum()
    hmm.transmat_  = np.clip(ensure_stochastic(params.A),  eps, 1.0)
    hmm.transmat_  = hmm.transmat_ / hmm.transmat_.sum(axis=1, keepdims=True)
    hmm.means_     = params.means
    hmm.covars_    = np.maximum(params.covs, 1e-6)
    hmm.covars_ = np.maximum(params.covs, 1e-3)  # was 1e-6; raise the floor
    # optional: also set attribute to keep it from shrinking too far during EM
    setattr(hmm, "min_covar", 1e-3)


    # Fit EM on TRAIN (respecting sequence boundaries)
    hmm.fit(Xtr, lengths=lengths)

    # Log-likelihood curve (if available)
    hist = getattr(hmm.monitor_, "history", None)
    if hist:
        plt.figure(figsize=(5,3))
        plt.plot(hist, marker="o")
        plt.xlabel("EM iteration"); plt.ylabel("Log-likelihood")
        plt.title("Baum–Welch Log-likelihood")
        plt.tight_layout()
        plt.savefig(os.path.join(figs, "em_loglikelihood.png"))
        plt.close()
        print("✓ Wrote figures/em_loglikelihood.png")

    # Extract refined params
    means_em, covs_em = hmm.means_, hmm.covars_
    A_em, pi_em       = hmm.transmat_, hmm.startprob_

    # Save EM transition matrix
    heatmap(A_em, xticklabels=labels_str, yticklabels=labels_str,
            title="Transition Matrix (EM)", path=os.path.join(figs, "transition_matrix_em.png"))
    print("✓ Wrote figures/transition_matrix_em.png")

    # Decode val/test using our Viterbi + EM params
    Xv = val[cols].to_numpy(); yv = val["y"].to_numpy()
    Xt = test[cols].to_numpy(); yt = test["y"].to_numpy()

    decode_and_report(Xv, yv, means_em, covs_em, A_em, pi_em, labels_str, "val", tables)
    decode_and_report(Xt, yt, means_em, covs_em, A_em, pi_em, labels_str, "test", tables)

    print("✓ EM complete: metrics_*_em.csv & confusion_*_em.csv saved.")

if __name__ == "__main__":
    main()
