#!/usr/bin/env python
"""
Validates cleaned CSVs created by 02a_unpack_and_merge.py.
Checks: required columns, Hz range, single-activity per file.
Run:
  python scripts/01_validate_raw.py
  python scripts/01_validate_raw.py --dirs data/session_A data/session_B
"""
import sys, pathlib, argparse, glob, os
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

REQUIRED = ['timestamp','ax','ay','az','gx','gy','gz','activity','session_id']

def hz_of(df: pd.DataFrame) -> float:
    t = df['timestamp'].to_numpy()
    if t.size < 2: return float("nan")
    dt = np.diff(t)
    # guard tiny or zero dt
    dt = dt[dt > 0]
    return 1.0 / np.median(dt) if dt.size else float("nan")

def validate_file(path: str):
    issues = []
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return [f"read error: {e}"]
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing: issues.append(f"missing columns: {missing}")
    if 'timestamp' in df.columns:
        hz = hz_of(df)
        if not (45 <= hz <= 110):
            issues.append(f"Hz out of range (~{hz:.1f})")
    if 'activity' in df.columns:
        if df['activity'].nunique() != 1:
            issues.append(f"multiple activities: {df['activity'].unique().tolist()}")
    return issues

def summarize(paths):
    rows = []
    for p in paths:
        try:
            df = pd.read_csv(p, usecols=['activity','session_id'])
            rows.append(df.iloc[:1])  # single-activity file → first row is fine
        except Exception:
            pass
    if rows:
        meta = pd.concat(rows, ignore_index=True)
        print("\nSummary (files detected):")
        print(meta.value_counts(['session_id','activity']).rename('files').reset_index())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["data/session_A","data/session_B"], help="Directories to scan")
    ap.add_argument("--pattern", default="*_cleaned.csv", help="Glob for cleaned files")
    args = ap.parse_args()

    paths = []
    for d in args.dirs:
        paths.extend(sorted(glob.glob(os.path.join(d, args.pattern))))
    if not paths:
        print("No cleaned files found. Run scripts/02a_unpack_and_merge.py first.")
        return

    ok, warn = 0, 0
    for p in paths:
        issues = validate_file(p)
        if issues:
            warn += 1
            print(f"WARN {p} -> " + "; ".join(issues))
        else:
            ok += 1
            print(f"OK   {p}")
    print(f"\nChecked {len(paths)} files → OK: {ok}, WARN: {warn}")
    summarize(paths)

if __name__ == "__main__":
    main()
