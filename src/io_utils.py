import pandas as pd
from pathlib import Path
from .config import CFG

def load_session(session_dir: str) -> pd.DataFrame:
    p = Path(session_dir)
    dfs = []
    for f in sorted(p.glob("*.csv")):
        df = pd.read_csv(f)
        df["session_id"] = p.name
        dfs.append(df)
    if not dfs:
        raise FileNotFoundError(f"No CSV files in {session_dir}")
    out = pd.concat(dfs, ignore_index=True)
    # normalize expected columns if needed
    # rename columns from app export here to match CFG['data'].combined_cols
    return out

def sanity_checks(df: pd.DataFrame) -> None:
    required = set(CFG["data"].combined_cols)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if df["timestamp"].isna().any():
        raise ValueError("Timestamps contain NaNs.")
