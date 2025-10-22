import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from .config import CFG

def _magnitude(ax, ay, az):
    return np.sqrt(ax * ax + ay * ay + az * az)

def _safe_corr(a, b):
    # Avoid NaNs when either array is (near) constant
    if a.size == 0 or b.size == 0:
        return 0.0
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    c = np.corrcoef(a, b)[0, 1]
    # Cast to float to keep pandas happy
    return float(np.nan_to_num(c, nan=0.0, posinf=0.0, neginf=0.0))

def compute_features(window_raw: pd.Series) -> pd.DataFrame:
    rows = []
    for wdf in window_raw:
        feats = {}

        ax = wdf["ax"].to_numpy()
        ay = wdf["ay"].to_numpy()
        az = wdf["az"].to_numpy()
        gx = wdf["gx"].to_numpy()
        gy = wdf["gy"].to_numpy()
        gz = wdf["gz"].to_numpy()

        # ----- time-domain stats -----
        for name, arr in (("ax", ax), ("ay", ay), ("az", az),
                          ("gx", gx), ("gy", gy), ("gz", gz)):
            feats[f"{name}_mean"] = float(arr.mean())
            feats[f"{name}_std"]  = float(arr.std())
            feats[f"{name}_var"]  = float(arr.var())
            feats[f"{name}_ptp"]  = float(np.ptp(arr))  # NumPy 2.0 safe

        if CFG["feats"].use_magnitude:
            amag = _magnitude(ax, ay, az)
            feats["amag_mean"] = float(amag.mean())
            feats["amag_std"]  = float(amag.std())

        if CFG["feats"].include_correlations:
            feats["corr_ax_ay"] = _safe_corr(ax, ay)
            feats["corr_ax_az"] = _safe_corr(ax, az)
            feats["corr_ay_az"] = _safe_corr(ay, az)

        # ----- frequency-domain stats (accelerometer only, by default) -----
        if CFG["feats"].use_frequency:
            hz = CFG["data"].sampling_hz
            n = ax.size
            if n > 0:
                for name, arr in (("ax", ax), ("ay", ay), ("az", az)):
                    yf = np.abs(rfft(arr))
                    # Energy (sum of squared magnitudes)
                    feats[f"{name}_spec_energy"] = float(np.sum(yf ** 2))
                    # Dominant frequency (ignore DC if desired)
                    if yf.size > 1:
                        idx = int(np.argmax(yf[1:])) + 1  # skip DC
                        xf = rfftfreq(n, 1 / hz)
                        feats[f"{name}_domfreq"] = float(xf[idx])
                    else:
                        feats[f"{name}_domfreq"] = 0.0

        rows.append(feats)

    df = pd.DataFrame(rows)
    # Final safety: replace inf/nan
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df
