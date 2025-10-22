#!/usr/bin/env python
"""
Card 9: Standardize features and create train/val/test splits.

- Reads tables/features_session_A.csv and tables/features_session_B.csv
- Temporal split per source_file in Session A: first 80% -> train, last 20% -> val
- Session B -> test
- Standardize with StandardScaler fit on TRAIN ONLY
- Save CSVs: tables/train.csv, tables/val.csv, tables/test.csv
- Save scaler: models/scaler.pkl
- Save label map: tables/label_map.json
"""
import sys, pathlib, argparse, json, os
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import CFG

def load_features(a_path: str, b_path: str):
    A = pd.read_csv(a_path)
    B = pd.read_csv(b_path)
    if "label" not in A.columns or "source_file" not in A.columns:
        raise ValueError("Session A features missing required columns ('label','source_file').")
    if "label" not in B.columns or "source_file" not in B.columns:
        raise ValueError("Session B features missing required columns ('label','source_file').")
    return A, B

def label_map_from_cfg():
    states = list(CFG["hmm"].states)
    # map label string -> index following HMMSpec.states order
    return {s: i for i, s in enumerate(states)}

def split_session_a_temporal(A: pd.DataFrame, frac_train: float = 0.8):
    parts = []
    for src, g in A.groupby("source_file", sort=False):
        n = len(g)
        k = max(1, int(np.floor(n * frac_train)))
        g = g.reset_index(drop=True)
        g_train = g.iloc[:k].copy()
        g_val   = g.iloc[k:].copy()
        parts.append(("train", g_train))
        if len(g_val) > 0:
            parts.append(("val", g_val))
    train = pd.concat([p for t,p in parts if t=="train"], ignore_index=True)
    val   = pd.concat([p for t,p in parts if t=="val"], ignore_index=True) if any(t=="val" for t,_ in parts) else pd.DataFrame(columns=A.columns)
    return train, val

def select_feature_columns(df: pd.DataFrame):
    # everything except label/source_file is a numeric feature
    drop_cols = {"label","source_file"}
    cols = [c for c in df.columns if c not in drop_cols]
    # keep only numeric
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    return num_cols

def standardize_and_save(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame,
                         feat_cols, label_map, out_dir: str, model_dir: str):
    from sklearn.preprocessing import StandardScaler
    import joblib

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    Path(model_dir).mkdir(parents=True, exist_ok=True)

    # map labels
    train = train.copy(); val = val.copy(); test = test.copy()
    train["y"] = train["label"].map(label_map).astype(int)
    val["y"]   = val["label"].map(label_map).astype(int)
    test["y"]  = test["label"].map(label_map).astype(int)

    # fit scaler on TRAIN ONLY
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train[feat_cols].to_numpy())
    X_val   = scaler.transform(val[feat_cols].to_numpy()) if len(val) else np.empty((0, len(feat_cols)))
    X_test  = scaler.transform(test[feat_cols].to_numpy())

    # Save scaler
    joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))

    # write out CSVs with standardized features + y + source_file
    df_train = pd.DataFrame(X_train, columns=feat_cols)
    df_train["y"] = train["y"].to_numpy()
    df_train["label"] = train["label"].to_numpy()
    df_train["source_file"] = train["source_file"].to_numpy()
    df_train.to_csv(os.path.join(out_dir, "train.csv"), index=False)

    df_val = pd.DataFrame(X_val, columns=feat_cols)
    df_val["y"] = val["y"].to_numpy()
    df_val["label"] = val["label"].to_numpy()
    df_val["source_file"] = val["source_file"].to_numpy()
    df_val.to_csv(os.path.join(out_dir, "val.csv"), index=False)

    X_test_df = pd.DataFrame(X_test, columns=feat_cols)
    X_test_df["y"] = test["y"].to_numpy()
    X_test_df["label"] = test["label"].to_numpy()
    X_test_df["source_file"] = test["source_file"].to_numpy()
    X_test_df.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    # save label map
    with open(os.path.join(out_dir, "label_map.json"), "w") as f:
        json.dump(label_map, f, indent=2)

    # Tiny summary
    print(f"✓ Saved scaler to {os.path.join(model_dir, 'scaler.pkl')}")
    print(f"✓ Wrote {os.path.join(out_dir, 'train.csv')}  n={len(df_train)}")
    print(f"✓ Wrote {os.path.join(out_dir, 'val.csv')}    n={len(df_val)}")
    print(f"✓ Wrote {os.path.join(out_dir, 'test.csv')}   n={len(X_test_df)}")
    print(f"✓ Label map: {os.path.join(out_dir, 'label_map.json')}")
    return df_train, df_val, X_test_df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="tables/features_session_A.csv")
    ap.add_argument("--b", default="tables/features_session_B.csv")
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--out-dir", default="tables")
    ap.add_argument("--model-dir", default="models")
    args = ap.parse_args()

    A, B = load_features(args.a, args.b)
    label_map = label_map_from_cfg()

    feat_cols = select_feature_columns(A)
    if not feat_cols:
        raise ValueError("No numeric feature columns detected.")

    train, val = split_session_a_temporal(A, frac_train=args.train_frac)
    test = B.copy()

    # Basic sanity: no NaNs/Infs
    for name, df in [("train",train),("val",val),("test",test)]:
        if not np.isfinite(df[feat_cols].to_numpy()).all():
            raise ValueError(f"{name} features contain non-finite values.")

    standardize_and_save(train, val, test, feat_cols, label_map, args.out_dir, args.model_dir)

if __name__ == "__main__":
    main()
