"""
real_windows.py -- Cut labelled windows from real recordings (Step 1e).

Windows are taken from the band-pass filtered recording (same filter as the
simulator), only inside the fit window of each recording, where the
pseudo-label from the long fit is valid. The pseudo-label is the
instantaneous frequency of the fitted trajectory at the window centre.
"""
import numpy as np
import fit_mmr as F
import mmr_model as m


def cut_windows(rec, fit, fs, win_s, hop_s):
    """rec: raw (C, N); fit: dict with phi_max, D, f_nat, psi, n_fit.
    Returns X (W, C, n), f_inst (W,), centre index (W,) relative to the fit start."""
    y, _ = F.preprocess(rec, fs)                  # filtered, starts at the fit start t0
    n, h, n_fit = int(round(win_s * fs)), int(round(hop_s * fs)), int(fit["n_fit"])
    starts = np.arange(0, n_fit - n + 1, h)
    P, V = F.fitted_trajectory(fit, fs, n_fit)
    f_lab = m.instantaneous_frequency(P, V, fit["f_nat"])
    X = np.stack([y[:, s:s + n] for s in starts])
    centres = starts + n // 2
    return X, f_lab[centres], centres


def fit_from_row(row):
    """Row of exp*_fits.csv -> fit dict."""
    return dict(phi_max=np.deg2rad(row.phi_max_deg), D=row.D, f_nat=row.f_nat,
                psi=row.psi, n_fit=int(row.n_fit))
