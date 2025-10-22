#!/usr/bin/env python
"""
Builds a Baseline vs EM comparison for VAL and TEST.
Outputs:
  tables/summary_baseline_vs_em.csv
  figures/decoded_timeline_em.png   (best test file)
"""
import sys, pathlib, os, numpy as np, pandas as pd, matplotlib.pyplot as plt
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import CFG
from src.hmm_train import supervised_init, obs_logprob_sequence, ensure_stochastic
from src.viterbi import viterbi_log

TABLES, FIGS = "tables", "figures"
labels = list(CFG["hmm"].states)

def load_csv(name): return pd.read_csv(os.path.join(TABLES, name))
def macro_f1(df): return float(df["F1"].mean())

def decode_timeline_em():
    # optional: plot EM decoded vs true on the longest TEST file
    test = load_csv("test.csv")
    cols = [c for c in test.columns if c not in {"y","label","source_file"} and pd.api.types.is_numeric_dtype(test[c])]
    # pick longest
    fname = test.groupby("source_file").size().sort_values(ascending=False).index[0]
    seg = test[test["source_file"] == fname].reset_index(drop=True)

    # Load EM parameters from hmmlearn run by re-training quickly from TRAIN (lightweight)
    train = load_csv("train.csv")
    from hmmlearn.hmm import GaussianHMM
    from src.hmm_train import supervised_init
    params = supervised_init(train, {s:i for i,s in enumerate(labels)})

    # Fit very light EM (covars only) to avoid overfit shifts
    hmm = GaussianHMM(n_components=len(labels), covariance_type="diag",
                      n_iter=1, tol=1e-3, verbose=False, init_params="", params="c",
                      random_state=CFG["hmm"].random_seed)
    hmm.startprob_ = np.clip(ensure_stochastic(params.pi), 1e-12, 1.0); hmm.startprob_ /= hmm.startprob_.sum()
    hmm.transmat_  = np.clip(ensure_stochastic(params.A),  1e-12, 1.0); hmm.transmat_  /= hmm.transmat_.sum(axis=1, keepdims=True)
    hmm.means_     = params.means
    hmm.covars_    = np.maximum(params.covs, 1e-3)
    # Fit on train just to be consistent (sequence lengths by file)
    lengths = train.groupby("source_file").size().tolist()
    Xtr = train[cols].to_numpy()
    hmm.fit(Xtr, lengths=lengths)

    # Decode the selected test file with EM params
    X = seg[cols].to_numpy(); y_true = seg["y"].to_numpy()
    obs_log = obs_logprob_sequence(X, hmm.means_, hmm.covars_)
    y_pred = viterbi_log(obs_log,
                         np.log(np.clip(hmm.transmat_,  1e-12, 1.0)),
                         np.log(np.clip(hmm.startprob_, 1e-12, 1.0)))

    t = np.arange(len(y_true))
    plt.figure(figsize=(10,3))
    plt.plot(t, y_true, drawstyle="steps-post", label="True")
    plt.plot(t, y_pred, drawstyle="steps-post", alpha=0.85, label="Pred (EM)")
    plt.yticks(np.arange(len(labels)), labels)
    plt.xlabel("Window index"); plt.title(f"EM Decoded vs True — {fname}")
    plt.legend(); plt.tight_layout()
    out = os.path.join(FIGS, "decoded_timeline_em.png")
    plt.savefig(out); plt.close()
    print(f"✓ Wrote {out}")

def main():
    # Baseline
    val_b  = load_csv("metrics_val.csv")
    test_b = load_csv("metrics_test.csv")
    # EM
    val_em  = load_csv("metrics_val_em.csv")
    test_em = load_csv("metrics_test_em.csv")

    # Macro-F1s
    row = []
    row.append(dict(Split="Val",  Model="Baseline", MacroF1=macro_f1(val_b)))
    row.append(dict(Split="Val",  Model="EM",       MacroF1=macro_f1(val_em)))
    row.append(dict(Split="Test", Model="Baseline", MacroF1=macro_f1(test_b)))
    row.append(dict(Split="Test", Model="EM",       MacroF1=macro_f1(test_em)))
    out = pd.DataFrame(row)
    out.to_csv(os.path.join(TABLES, "summary_baseline_vs_em.csv"), index=False)
    print("✓ Wrote tables/summary_baseline_vs_em.csv")

    # Optional: an EM timeline figure for the report
    decode_timeline_em()

if __name__ == "__main__":
    main()
