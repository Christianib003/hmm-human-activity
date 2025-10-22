import numpy as np
import pandas as pd
from .config import CFG

def make_windows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[tuple[int,int]]]:
    hz = CFG["data"].sampling_hz
    w = int(CFG["window"].seconds * hz)
    step = int(w * (1 - CFG["window"].overlap))
    idx = np.arange(0, len(df) - w + 1, step)
    spans = [(i, i + w) for i in idx]

    X_rows = []
    y = []
    for i0, i1 in spans:
        slice_df = df.iloc[i0:i1]
        y.append(slice_df["activity"].mode().iloc[0])  # majority/most frequent
        X_rows.append(slice_df)  # features computed later
    return pd.Series(X_rows, name="window_raw"), pd.Series(y, name="label"), spans
