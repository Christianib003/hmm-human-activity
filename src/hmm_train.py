import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, Tuple
from .config import CFG

EPS = 1e-6  # numerical stability

@dataclass
class HMMParams:
    pi: np.ndarray        # (N,)
    A: np.ndarray         # (N,N)
    means: np.ndarray     # (N,D)
    covs: np.ndarray      # (N,D) for diag
    labels: Dict[int, str]  # index -> label

def _fit_emissions_gaussian_diag(X: np.ndarray, y: np.ndarray, N: int) -> Tuple[np.ndarray, np.ndarray]:
    """Fit per-state diagonal Gaussian emissions from labeled data."""
    D = X.shape[1]
    means = np.zeros((N, D), dtype=float)
    covs  = np.zeros((N, D), dtype=float)
    for k in range(N):
        Xk = X[y == k]
        if Xk.size == 0:
            # fallback if a state is missing in train
            means[k] = 0.0
            covs[k]  = 1.0
        else:
            means[k] = Xk.mean(axis=0)
            # diag covariance (variance) with floor
            v = Xk.var(axis=0)
            covs[k] = np.maximum(v, EPS)
    return means, covs

def _estimate_pi_A_from_sequence(y_seq: np.ndarray, N: int) -> Tuple[np.ndarray, np.ndarray]:
    """Estimate initial state distribution and transition matrix from labeled sequence."""
    # pi: distribution of first elements per file (we assume train.csv is concatenated; we’ll use per-file boundary)
    # Here we approximate with overall label frequency for pi, and bigram counts for A.
    pi = np.zeros(N, dtype=float)
    A  = np.zeros((N, N), dtype=float)
    if y_seq.size == 0:
        pi[:] = 1.0 / N
        A[:]  = 1.0 / N
        return pi, A

    # initial distribution ~ overall label proportion of first 5% items (proxy)
    m = max(1, int(0.05 * len(y_seq)))
    first_chunk = y_seq[:m]
    for s in range(N):
        pi[s] = np.sum(first_chunk == s)
    if pi.sum() == 0:
        pi[:] = 1.0 / N
    else:
        pi /= pi.sum()

    # transitions from consecutive labels (avoid wrapping across file boundaries by ignoring impossible negatives)
    for i in range(len(y_seq) - 1):
        A[y_seq[i], y_seq[i+1]] += 1.0
    # smoothing
    A += 1.0
    A /= A.sum(axis=1, keepdims=True)
    return pi, A

def log_gaussian_diag(x: np.ndarray, mean: np.ndarray, var: np.ndarray) -> float:
    """Log N(x | mean, diag(var))."""
    D = x.shape[-1]
    var = np.maximum(var, EPS)
    return -0.5 * (np.sum(np.log(2.0 * np.pi * var)) + np.sum(((x - mean) ** 2) / var))

def obs_logprob_sequence(X: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Return (T,N) matrix of log p(x_t | state)."""
    T, D = X.shape
    N = means.shape[0]
    out = np.zeros((T, N), dtype=float)
    for t in range(T):
        for k in range(N):
            out[t, k] = log_gaussian_diag(X[t], means[k], covs[k])
    return out

def supervised_init(train_df: pd.DataFrame, label_map: Dict[str, int]) -> HMMParams:
    """Build HMM from TRAIN set with supervised labels."""
    # Select features (all numeric except y/label/source_file)
    drop_cols = {"y", "label", "source_file"}
    feat_cols = [c for c in train_df.columns if c not in drop_cols and pd.api.types.is_numeric_dtype(train_df[c])]
    X = train_df[feat_cols].to_numpy(dtype=float)
    y = train_df["y"].to_numpy(dtype=int)

    N = len(CFG["hmm"].states)
    means, covs = _fit_emissions_gaussian_diag(X, y, N)
    # for pi & A we need one long sequence order—train.csv preserves temporal order within each file chunk already
    pi, A = _estimate_pi_A_from_sequence(y, N)
    labels = {i: s for i, s in enumerate(CFG["hmm"].states)}
    return HMMParams(pi=pi, A=A, means=means, covs=covs, labels=labels)

def ensure_stochastic(vec_or_mat: np.ndarray) -> np.ndarray:
    """Normalize to sum-1 (row-wise for matrix)."""
    arr = np.asarray(vec_or_mat, dtype=float).copy()
    if arr.ndim == 1:
        s = arr.sum()
        if s <= 0: return np.ones_like(arr) / len(arr)
        return arr / s
    elif arr.ndim == 2:
        s = arr.sum(axis=1, keepdims=True)
        s[s <= 0] = 1.0
        return arr / s
    return arr
