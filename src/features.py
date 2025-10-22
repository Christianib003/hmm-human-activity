import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq
from .config import CFG

def _magnitude(ax, ay, az):
    return np.sqrt(ax*ax + ay*ay + az*az)

def compute_features(window_raw: pd.Series) -> pd.DataFrame:
    rows = []
    for wdf in window_raw:
        feats = {}
        # time-domain (accel)
        ax, ay, az = wdf["ax"].to_numpy(), wdf["ay"].to_numpy(), wdf["az"].to_numpy()
        gx, gy, gz = wdf["gx"].to_numpy(), wdf["gy"].to_numpy(), wdf["gz"].to_numpy()

        for name, arr in (("ax",ax),("ay",ay),("az",az),("gx",gx),("gy",gy),("gz",gz)):
            feats[f"{name}_mean"] = arr.mean()
            feats[f"{name}_std"]  = arr.std()
            feats[f"{name}_var"]  = arr.var()
            feats[f"{name}_ptp"]  = arr.ptp()  # peak-to-peak

        if CFG["feats"].use_magnitude:
            amag = _magnitude(ax, ay, az)
            feats["amag_mean"] = amag.mean()
            feats["amag_std"]  = amag.std()

        if CFG["feats"].include_correlations:
            feats["corr_ax_ay"] = np.corrcoef(ax, ay)[0,1]
            feats["corr_ax_az"] = np.corrcoef(ax, az)[0,1]
            feats["corr_ay_az"] = np.corrcoef(ay, az)[0,1]

        if CFG["feats"].use_frequency:
            hz = CFG["data"].sampling_hz
            for name, arr in (("ax",ax),("ay",ay),("az",az)):
                yf = np.abs(rfft(arr))
                xf = rfftfreq(arr.size, 1/hz)
                # dominant frequency & spectral energy
                dom = xf[np.argmax(yf)]
                feats[f"{name}_domfreq"] = float(dom)
                feats[f"{name}_spec_energy"] = float((yf**2).sum())

        rows.append(feats)
    return pd.DataFrame(rows)
