"""
features_allch.py -- ORIGINAL feature set with the all-channel comparator (kept only
for the ablation analysis of Step 3c; see features.py for the current version).

features.py -- Physics-based features of one window for the ML correction model (Step 3).

The ML model predicts the correction  delta_f = f_label - f_nlls  to the
damped-sinusoid NLLS estimate f_nlls (the comparator of H1). Features describe
what could make f_nlls wrong:

  win_ms               window length
  f_nlls               H1 comparator: channel-0 damped-sinusoid NLLS with FFT fallback (Hz),
                       its damping lam, and a flag whether the fallback was used
  d_fft                f_fft  - f_nlls     (two estimators that react differently to interference)
  d_mains              f_nlls_mains - f_nlls, where f_nlls_mains is the channel-0 NLLS with the
                       mains harmonics 650/750/850/950 Hz added as known-frequency terms
  d_half               FFT frequency of the 2nd half minus the 1st half (chirp inside the window)
  rel_resid            rms of the NLLS residual / rms of the window (channel 0)
  mains_a_k, mains_b_k for k in 650/750/850/950 Hz: cos/sin coefficients of that harmonic
                       in the NLLS residual of channel 0, divided by the resonance amplitude,
                       with phase measured relative to the fitted resonance at the window centre
  amp_ratio_1, _2      rms of channels 1 and 2 relative to channel 0
  log_amp              log10 of the channel-0 rms (signal level)

All frequency features are differences to f_nlls (except f_nlls itself), so the model
learns a correction, not the absolute frequency.
"""
import numpy as np
from scipy.optimize import least_squares
import baselines as B

MAINS = np.array([650.0, 750.0, 850.0, 950.0])
NAMES = (["win_ms", "f_nlls", "lam", "fallback", "d_fft", "d_mains", "d_half", "rel_resid"]
         + [f"mains_{c}_{int(h)}" for h in MAINS for c in ("a", "b")]
         + ["amp_ratio_1", "amp_ratio_2", "log_amp"])


def _basis(f, lam, t):
    e = np.exp(-lam * t)
    return np.stack([e * np.cos(2 * np.pi * f * t), e * np.sin(2 * np.pi * f * t)], 1)


def _mains_cols(t):
    return np.concatenate([np.cos(2 * np.pi * np.outer(t, MAINS)), np.sin(2 * np.pi * np.outer(t, MAINS))], 1)


def _resid_with_mains(theta, X, t, M):
    A = np.concatenate([_basis(theta[0], theta[1], t), M], 1)
    c, *_ = np.linalg.lstsq(A, X.T, rcond=None)
    return (X - (A @ c).T).ravel()


def window_features(X, fs, win_ms):
    n = X.shape[1]
    t = (np.arange(n) - n // 2) / fs
    Xn = X / np.abs(X).max()
    f_fft = B.fft_peak(X, fs)

    # ORIGINAL comparator: damped-sinusoid NLLS on all three channels (paper's equal weighting)
    sol = least_squares(B._damped_resid, [f_fft, 3.0], args=(Xn, t),
                        bounds=([B.BAND[0], -50.0], [B.BAND[1], 200.0]))
    f_nlls, lam = sol.x
    failed = False

    # same all-channel NLLS with the mains harmonics as known-frequency nuisance terms
    M = _mains_cols(t)
    sol_m = least_squares(_resid_with_mains, [f_nlls, lam], args=(Xn, t, M),
                          bounds=([B.BAND[0], -50.0], [B.BAND[1], 200.0]))
    f_mains = sol_m.x[0]

    # chirp: FFT frequency of second half minus first half
    h = n // 2
    d_half = B.fft_peak(X[:, h:], fs) - B.fft_peak(X[:, :h], fs)

    # residual of the plain NLLS in channel 0, projected on the mains harmonics,
    # expressed relative to the fitted resonance (amplitude and phase at the centre)
    A = _basis(f_nlls, lam, t)
    c0, *_ = np.linalg.lstsq(A, Xn[0], rcond=None)
    r0 = Xn[0] - A @ c0
    amp = np.hypot(*c0) + 1e-12
    phase = np.arctan2(-c0[1], c0[0])                          # resonance phase at t = 0
    cm, *_ = np.linalg.lstsq(M, r0, rcond=None)
    z = (cm[:len(MAINS)] - 1j * cm[len(MAINS):]) * np.exp(-1j * phase) / amp
    rel_resid = r0.std() / Xn[0].std()

    rms = X.std(axis=1)
    feats = [win_ms, f_nlls, lam, float(failed), f_fft - f_nlls, f_mains - f_nlls, d_half, rel_resid]
    for k in range(len(MAINS)):
        feats += [z[k].real, z[k].imag]
    feats += [rms[1] / rms[0], rms[2] / rms[0], np.log10(rms[0])]
    return np.array(feats), f_nlls, f_mains, f_fft
