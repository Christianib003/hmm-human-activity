"""
Builds sliding windows and features from *_cleaned.csv files.

Input:
  data/session_A/*_cleaned.csv
  data/session_B/*_cleaned.csv

Output (in /tables):
  features_session_A.csv         # all windows from session A (with labels)
  features_session_B.csv         # all windows from session B (with labels)
  features_summary.txt           # quick counts per activity + window stats

Run:
  python scripts/03_window_and_features.py
Optional:
  --win-seconds 2.0 --overlap 0.5
"""
import sys, pathlib, argparse, glob, os
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

from src.config import CFG
from src.features import compute_features

def sliding_spans(n_rows: int, hz: int, win_seconds: float, overlap: float):
    w = int(round(win_seconds * hz))
    step = max(1, int(round(w * (1 - overlap))))
    if w <= 1 or step < 1:
        raise ValueError("Window size/overlap produced invalid step.")
    starts = np.arange(0, n_rows - w + 1, step, dtype=int)
    return [(s, s + w) for s in starts], w, step

def process_file(path: str, win_seconds: float, overlap: float, hz: int):
    df = pd.read_csv(path)
    # enforce expected columns
    req = ['timestamp','ax','ay','az','gx','gy','gz','activity','session_id']
    if not set(req).issubset(df.columns):
        raise ValueError(f"{os.path.basename(path)} missing columns: {set(req) - set(df.columns)}")
    # build spans
    spans, w, step = sliding_spans(len(df), hz, win_seconds, overlap)
    # build per-window raw DataFrame slices (for feature fn)
    window_raw = []
    labels = []
    for i0, i1 in spans:
        slice_df = df.iloc[i0:i1]
        # label: majority activity (should be single activity per file)
        label = slice_df['activity'].mode().iloc[0]
        labels.append(label)
        window_raw.append(slice_df)
    # compute features
    feats = compute_features(pd.Series(window_raw, name="window_raw"))
    feats['label'] = labels
    feats['source_file'] = os.path.basename(path)
    return feats, dict(windows=len(spans), rows=len(df), win_size=w, step=step)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--win-seconds", type=float, default=CFG["window"].seconds)
    ap.add_argument("--overlap", type=float, default=CFG["window"].overlap)
    ap.add_argument("--hz", type=int, default=CFG["data"].sampling_hz)
    ap.add_argument("--a-dir", default="data/session_A")
    ap.add_argument("--b-dir", default="data/session_B")
    ap.add_argument("--out-dir", default="tables")
    args = ap.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # gather files
    files_A = sorted(glob.glob(os.path.join(args.a_dir, "*_cleaned.csv")))
    files_B = sorted(glob.glob(os.path.join(args.b_dir, "*_cleaned.csv")))
    if not files_A or not files_B:
        print("No *_cleaned.csv files found. Run scripts/02_unpack_and_merge.py first.")
        return

    # process
    all_A, all_B = [], []
    stats_rows = []

    for p in files_A:
        feats, stats = process_file(p, args.win_seconds, args.overlap, args.hz)
        all_A.append(feats)
        stats_rows.append({"session":"A", "file":os.path.basename(p), **stats})

    for p in files_B:
        feats, stats = process_file(p, args.win_seconds, args.overlap, args.hz)
        all_B.append(feats)
        stats_rows.append({"session":"B", "file":os.path.basename(p), **stats})

    A = pd.concat(all_A, ignore_index=True)
    B = pd.concat(all_B, ignore_index=True)

    # save
    a_out = os.path.join(args.out_dir, "features_session_A.csv")
    b_out = os.path.join(args.out_dir, "features_session_B.csv")
    A.to_csv(a_out, index=False)
    B.to_csv(b_out, index=False)

    # summary
    lines = []
    lines.append(f"Window seconds: {args.win_seconds}  Overlap: {args.overlap}  Hz: {args.hz}")
    lines.append("\nCounts per activity (Session A):")
    lines.append(A['label'].value_counts().to_string())
    lines.append("\nCounts per activity (Session B):")
    lines.append(B['label'].value_counts().to_string())
    lines.append("\nPer-file window stats:")
    stats_df = pd.DataFrame(stats_rows)
    lines.append(stats_df.to_string(index=False))
    with open(os.path.join(args.out_dir, "features_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    print(f"✓ Wrote {a_out} and {b_out}")
    print(f"✓ Summary: {os.path.join(args.out_dir, 'features_summary.txt')}")

if __name__ == "__main__":
    main()
