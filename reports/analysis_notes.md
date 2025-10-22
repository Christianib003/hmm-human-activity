# Analysis & Reflection — HMM HAR

## Data & Setup (short)
- Phone: Android, Sensor Logger; **Accel+Gyro @ 100 Hz**.
- Placements: Standing/Walking/Jumping in **front pocket (screen out, upside-down)**; **Still on table** (screen up).
- Windowing: **2.0 s**, **75% overlap**; features: time + magnitude + simple FFT + correlations.
- Splits: Session A → temporal **80/20** (train/val), Session B → **test**.
- Standardization: **fit on train only**, applied to val/test.

## Baseline HMM (supervised init)
- States: standing, walking, jumping, still (diag Gaussians).
- Initialization: π, A from labeled transitions; means/vars from class-conditional stats.
- Decoding: **custom Viterbi** (log-domain).
- **Validation**: **Acc = 1.00** (very small val set).
- **Test**: **Acc = 0.935**  
  - Per-class (from confusion/metrics):
    - standing: Prec 0.818, **Sens 1.00**
    - walking:  Prec 1.000, **Sens 0.80**  ← main weakness
    - jumping:  Prec 1.000, **Sens 1.00**
    - still:    Prec 1.000, **Sens 1.00**

**Takeaway:** Baseline generalizes very well; **walking** sometimes looks like standing in short windows.

## Baum–Welch (EM) refinement
- Tried hmmlearn EM; log-likelihood showed non-monotone steps on small data.
- Results (selected run):
  - **Val (EM)**: **Acc = 1.00**
  - **Test (EM)**: **Acc = 0.839**  ← **worse than baseline**
- Interpretation: EM overfit with limited data (covariances shrink; π/A shift hurt generalization).
- Stabilization tried: fixing π/A, covariance floors; still didn’t beat baseline.

**Decision:** **Keep the baseline model** as primary; report EM as an attempted improvement with analysis.

## Error Analysis (concise)
- Most errors: **walking ⇄ standing** (low-dynamic walking segments).
- “Still” and “jumping” are separable (flat vs high-amplitude, clear dominant freq).
- Placement/orientation: Still is on table; others are pocket — model handled this well due to magnitude features.

## Threats to Validity
- Small dataset (windows per class modest) → high variance estimates; EM unstable.
- Single-device, controlled paths → limited environmental diversity.
- Label purity assumed per file; any handling at edges mitigated via **1.5 s trim**.

## What helped
- **75% overlap** increased window count to hit the “≈50 samples” target.
- **Magnitude features** reduced orientation sensitivity.
- **Temporal split** per file avoided train/val leakage.

## Future Work / Optionals (post-report)
- Update covariances only in EM (`params="c"`) with stronger floor (e.g., `1e-2`) and ≤5 iterations.
- Add orientation-robust or gravity-compensated features; try spectral bandpower.
- Try HMM with tied covariances (shared diagonal) to regularize.
- Evaluate alternate placements or another participant to improve robustness.

## Figures & Tables (paths)
- Baseline: `figures/transition_matrix_baseline.png`, `figures/decoded_timeline_baseline.png`, `figures/confusion_val.png`, `figures/confusion_test.png`
- EM: `figures/em_loglikelihood.png`, `figures/transition_matrix_em.png` (optional `figures/decoded_timeline_em.png`)
- Comparison table: `tables/summary_baseline_vs_em.csv`
