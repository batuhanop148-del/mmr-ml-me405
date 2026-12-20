"""Figure for Step 1c: channel-0 spectrum of real residuals of a held-out level
vs. the two noise models built from the other four levels. 0.2 s windows give
~5 Hz resolution, enough to resolve the 50 Hz mains harmonics."""
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import welch
from noise_model import NoiseModel
Z = np.load("../processed/exp1_residuals.npz"); fs = float(Z["fs"])
L = 4; held = list(range(10*L, 10*L+10)); cal = [i for i in range(50) if i not in held]
n = int(0.2 * fs); rng = np.random.default_rng(2)
nm = NoiseModel(Z, cal, fs)
Wr = np.stack([Z[f"r{i}"][:, :n] for i in held])
Wn, Ww = nm.sample(60, n, rng, "realistic"), nm.sample(60, n, rng, "white")
fig, ax = plt.subplots(figsize=(6.5, 3))
for W, lab, st in [(Wr, "real residual, held-out level 5", "-"), (Wn, "realistic noise model", "--"),
                   (Ww, "band-limited white noise", ":")]:
    f, P = welch(W[:, 0], fs, nperseg=n, window="hann", axis=-1)
    ax.semilogy(f, P.mean(0), st, lw=0.9, label=lab)
ax.set(xlim=(600, 1950), ylim=(1e-17, 1e-12), xlabel="frequency / Hz",
       ylabel=r"PSD, channel 0 / V$^2$ Hz$^{-1}$")
ax.axvline(810, color="gray", lw=0.6)
ax.text(818, 4e-13, "MMR\n(810 Hz)", fontsize=7, color="gray")
ax.legend(fontsize=7, loc="lower left"); fig.tight_layout()
fig.savefig("../fig_step1c_noise_psd.png", dpi=200)
