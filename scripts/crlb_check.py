"""Cramer-Rao lower bound (CRLB) for the frequency of one sinusoid in noise,
using the measured noise PSD near the resonance (Step 2 interpretation).
For a real sinusoid of amplitude A in noise with one-sided PSD S near its
frequency, observed for T seconds:  sigma_f >= sqrt(3 S / (2 pi^2 A^2 T^3)).
(Derived from var(omega) >= 12 sigma^2 / (A^2 N^3) with sigma^2 = S fs/2.)
Only channel 0 is used, so this is the bound for a single-channel estimator."""
import h5py, numpy as np, pandas as pd
from scipy.signal import welch
from real_windows import cut_windows, fit_from_row
Z = np.load("../processed/exp1_residuals.npz"); fs = float(Z["fs"])
fits = pd.read_csv("../processed/exp1_fits.csv")
with h5py.File("/mnt/user-data/uploads/Exp1_MMRS.h5") as f: data = f["data"][()]
# local PSD of the residual (ch0) in 780-840 Hz, averaged over all recordings
S_loc = []
for i in range(50):
    f, P = welch(Z[f"r{i}"][0], fs, nperseg=8192)
    S_loc.append(np.median(P[(f > 780) & (f < 840)]))
S = np.median(S_loc)
print(f"noise PSD near 810 Hz (ch0): {S:.2e} V^2/Hz")
for ms in (16, 25, 50):
    T = ms * 1e-3; sig = []
    for r, row in fits.iterrows():
        X, _, _ = cut_windows(data[r].astype(float), fit_from_row(row), fs, T, 0.02)
        A = np.sqrt(2) * X[:, 0].std(axis=1)                 # amplitude of the dominant sinusoid
        sig.append(np.sqrt(3 * S / (2 * np.pi**2 * A**2 * T**3)))
    sig = np.concatenate(sig)
    # median |error| of an unbiased Gaussian estimator = 0.674 sigma
    print(f"{ms} ms: CRLB sigma_f median {np.median(sig):.3f} Hz -> expected median |error| {0.674*np.median(sig):.3f} Hz")
