#!/usr/bin/env python
"""
Unpacks Sensor Logger (Android) 'CSV in Zip File (per sensor)' exports,
merges accelerometer + gyroscope streams by nearest timestamp,
adds activity/session labels from filename, trims edges, and writes *_cleaned.csv.

Run (from project root):
  python scripts/02a_unpack_and_merge.py
Optional args:
  --dirs data/session_A data/session_B
  --trim-sec 1.5
  --tol 0.01           # seconds tolerance for asof-merge (10 ms for 100 Hz)
  --overwrite          # allow overwriting existing *_cleaned.csv
"""
import sys, pathlib, argparse, re, io, zipfile
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

# Column name variants we’ve seen from Sensor Logger
ACC_CANDS = [
    # Your minimal header variant
    {"time":"timestamp", "x":"ax", "y":"ay", "z":"az"},
    # Other common variants
    {"time":"timestamp","accX":"ax","accY":"ay","accZ":"az"},
    {"Timestamp":"timestamp","Accelerometer X (m/s^2)":"ax","Accelerometer Y (m/s^2)":"ay","Accelerometer Z (m/s^2)":"az"},
    {"timestamp":"timestamp","acc_x":"ax","acc_y":"ay","acc_z":"az"},
]

GYR_CANDS = [
    # Your minimal header variant
    {"time":"timestamp", "x":"gx", "y":"gy", "z":"gz"},
    # Other common variants
    {"time":"timestamp","gyroX":"gx","gyroY":"gy","gyroZ":"gz"},
    {"Timestamp":"timestamp","Gyroscope X (rad/s)":"gx","Gyroscope Y (rad/s)":"gy","Gyroscope Z (rad/s)":"gz"},
    {"timestamp":"timestamp","gyro_x":"gx","gyro_y":"gy","gyro_z":"gz"},
]

ACTIVITY_FROM_NAME = {
    "standing":"standing",
    "walking":"walking",
    "jumping":"jumping",
    "still_table":"still",  # preferred explicit naming
    "still":"still",
}

def parse_activity_and_session(fname: str):
    lower = fname.lower()
    session_id = "session_A" if "sessiona" in lower else ("session_B" if "sessionb" in lower else "unknown")
    for k,v in ACTIVITY_FROM_NAME.items():
        if k in lower:
            return v, session_id
    m = re.search(r"(standing|walking|jumping|still)", lower)
    return (m.group(1) if m else "unknown"), session_id

def to_seconds(ts: pd.Series) -> pd.Series:
    """Handle numeric (ns/ms/s) or ISO timestamps; return float seconds since epoch."""
    s = pd.to_numeric(ts, errors="coerce")
    if s.notna().all():
        med = s.median()
        if med > 1e12: return (s / 1e9).astype(float) 
        if med > 1e9:  return (s / 1e3).astype(float) 
        return s.astype(float) 
    dt = pd.to_datetime(ts, errors="coerce", utc=True)
    if dt.notna().any():
        return (dt.view("int64") / 1e9).astype(float) 
    raise ValueError("Unrecognized timestamp format")

def rename_with(cands, df):
    for m in cands:
        if set(m.keys()).issubset(df.columns):
            return df.rename(columns=m)
    raise ValueError(f"Columns not recognized: {df.columns[:8].tolist()} ...")

def read_csv_from_zip(zf: zipfile.ZipFile, keywords):
    """Return first CSV whose name contains all keywords (case-insensitive)."""
    for info in zf.infolist():
        name = info.filename.lower()
        if name.endswith(".csv") and all(k in name for k in keywords):
            with zf.open(info) as f:
                return pd.read_csv(io.TextIOWrapper(f, encoding="utf-8"))
    return None

def process_zip(pzip: Path, trim_sec: float, tol: float, overwrite: bool):
    activity, session_id = parse_activity_and_session(pzip.name)
    if activity == "unknown" or session_id == "unknown":
        print(f"✗ {pzip.name} -> could not infer activity/session from name")
        return

    out = pzip.with_suffix("").with_name(pzip.stem + "_cleaned.csv")
    if out.exists() and not overwrite:
        print(f"• {out.name} exists, skipping (use --overwrite to regenerate)")
        return

    with zipfile.ZipFile(pzip, "r") as z:
        acc = read_csv_from_zip(z, ["acc"])
        gyr = read_csv_from_zip(z, ["gyro"])
        # fallbacks
        if acc is None:
            acc = read_csv_from_zip(z, ["accelerometer"])
        if gyr is None:
            gyr = read_csv_from_zip(z, ["gyroscope"])

    if acc is None or gyr is None:
        print(f"✗ {pzip.name} -> missing accel or gyro CSV inside the zip")
        return


    # normalize headers
    try:
        acc = rename_with(ACC_CANDS, acc)
        gyr = rename_with(GYR_CANDS, gyr)
    except Exception as e:
        print(f"✗ {pzip.name} -> {e}")
        return

    # timestamps -> seconds (float), sort
    acc["timestamp"] = to_seconds(acc["timestamp"])
    gyr["timestamp"] = to_seconds(gyr["timestamp"])
    acc = acc.sort_values("timestamp").reset_index(drop=True)
    gyr = gyr.sort_values("timestamp").reset_index(drop=True)

    # nearest-timestamp alignment (asof) with float keys
    merged = pd.merge_asof(acc, gyr, on="timestamp", direction="nearest", tolerance=tol)
    merged = merged.dropna(subset=["gx","gy","gz"]).reset_index(drop=True)

    # labels
    merged["activity"] = activity
    merged["session_id"] = session_id

    # edge trim
    if merged.shape[0] >= 3 and (merged["timestamp"].iloc[-1] - merged["timestamp"].iloc[0]) > 2 * trim_sec:
        t0, t1 = merged["timestamp"].iloc[0], merged["timestamp"].iloc[-1]
        keep = (merged["timestamp"] >= t0 + trim_sec) & (merged["timestamp"] <= t1 - trim_sec)
        merged = merged.loc[keep].reset_index(drop=True)

    # reorder & save
    merged = merged[["timestamp","ax","ay","az","gx","gy","gz","activity","session_id"]]
    merged.to_csv(out, index=False)
    print(f"✓ {out.name}  rows={len(merged)}  activity={activity}  session={session_id}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dirs", nargs="+", default=["data/session_A","data/session_B"], help="Directories with exported zips")
    ap.add_argument("--trim-sec", type=float, default=1.5, help="Seconds to trim from start/end")
    ap.add_argument("--tol", type=float, default=0.01, help="As-of merge tolerance in seconds")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing _cleaned.csv files")
    args = ap.parse_args()

    zips = []
    for d in args.dirs:
        zips.extend(sorted(Path(d).glob("*.zip")))
    if not zips:
        print("No .zip files found. Put Sensor Logger exports into data/session_A|B and re-run.")
        return
    for p in zips:
        process_zip(p, trim_sec=args.trim_sec, tol=args.tol, overwrite=args.overwrite)

if __name__ == "__main__":
    main()
