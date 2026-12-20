"""
noise_model.py -- Noise for simulated windows, calibrated on Exp1 residuals (Step 1c).

The residual of a fit (filtered data - model) is split into two parts:
  1. Mains harmonics: sinusoids at k * f0 (k = 12..40, i.e. 600-2000 Hz),
     f0 ~ 50 Hz estimated per recording. Per recording we store the complex
     amplitude of every harmonic in every channel.
  2. Broadband remainder: what is left after removing the harmonics.

Two noise types are generated (they are the two conditions of hypothesis H2):
  "realistic": harmonics of a randomly chosen calibration recording, shifted
               in time by a random amount (so their phases change consistently,
               as for a window starting at a random moment), plus a randomly
               placed segment of that recording's broadband remainder.
               This keeps the measured spectrum, the strengths of the harmonics
               and the correlation between channels.
  "white"    : independent Gaussian noise in every channel, band-limited to
               the 600-2000 Hz pass band of the data, with the same variance
               per channel as the realistic noise.
Only recordings passed as `record_ids` are used, so that a held-out
excitation level never influences the noise model (cross-validation).
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt

K = np.arange(12, 41)                     # harmonics inside 600-2000 Hz
F0_GRID = np.arange(49.95, 50.05, 0.0025)


def _harmonic_design(n, fs, f0, t0=0.0):
    t = t0 + np.arange(n) / fs
    ph = 2 * np.pi * np.outer(t, K * f0)
    return np.concatenate([np.cos(ph), np.sin(ph)], axis=1)     # (n, 2K)


def decompose(res, fs):
    """res (C, n) -> f0, complex harmonic amplitudes (K, C), broadband (C, n)."""
    best = None
    for f0 in F0_GRID:                      # f0 that explains most power
        A = _harmonic_design(res.shape[1], fs, f0)
        c, *_ = np.linalg.lstsq(A, res.T, rcond=None)
        e = res - (A @ c).T
        sse = np.sum(e**2)
        if best is None or sse < best[0]:
            best = (sse, f0, c, e)
    _, f0, c, e = best
    amp = c[:len(K)] - 1j * c[len(K):]      # a*cos + b*sin = Re{(a - ib) e^{i ph}}
    return f0, amp, e


class NoiseModel:
    def __init__(self, residuals, record_ids, fs, band=(600.0, 2000.0)):
        """residuals: dict or npz with arrays 'r{i}' of shape (C, n)."""
        self.fs = fs
        self.parts = [decompose(np.asarray(residuals[f"r{i}"]), fs) for i in record_ids]
        self.record_ids = list(record_ids)
        self.sos = butter(4, band, btype="band", fs=fs, output="sos")
        # per-channel variance of the realistic noise (harmonics + broadband)
        self.var = np.mean([np.var(self._realistic_one(p, p[2].shape[1], np.random.default_rng(0), start=0), axis=1)
                            for p in self.parts], axis=0)

    def _realistic_one(self, part, n, rng, start=None):
        f0, amp, bb = part
        tau = rng.uniform(0, 1 / 50.0)                # random time shift of the mains
        f0_s = f0 + rng.normal(0, 0.005)              # small spread of the mains frequency
        t = tau + np.arange(n) / self.fs
        ph = 2 * np.pi * np.outer(K * f0_s, t)        # (K, n)
        harm = np.real(amp[:, :, None] * np.exp(1j * ph)[:, None, :]).sum(axis=0)   # (C, n)
        if start is None:
            start = rng.integers(0, bb.shape[1] - n + 1)
        return harm + bb[:, start:start + n]

    def sample(self, n_windows, n, rng, kind="realistic"):
        """Returns (n_windows, C, n) noise windows."""
        C = self.parts[0][2].shape[0]
        if kind == "realistic":
            idx = rng.integers(0, len(self.parts), n_windows)
            return np.stack([self._realistic_one(self.parts[i], n, rng) for i in idx])
        if kind == "white":
            pad = 2000                                # avoid filter edge effects
            w = rng.standard_normal((n_windows, C, n + 2 * pad))
            w = sosfiltfilt(self.sos, w, axis=-1)[..., pad:pad + n]
            w /= w.std(axis=-1, keepdims=True).mean(axis=0, keepdims=True)
            return w * np.sqrt(self.var)[None, :, None]
        raise ValueError(kind)
