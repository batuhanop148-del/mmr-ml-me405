"""Combined Methods figure (report): (a) fitted f_nat of all Exp1 recordings by excitation level,
(b) channel-0 spectrum of real residuals of held-out level 5 vs. the two noise models built from
levels 1-4. Usage (from scripts/): python plot_methods_figure.py"""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
from scipy.signal import welch
from noise_model import NoiseModel
fits = pd.read_csv("../processed/exp1_fits.csv"); Z = np.load("../processed/exp1_residuals.npz"); fs = float(Z["fs"])
fig, ax = plt.subplots(1, 2, figsize=(5.35, 1.85), gridspec_kw=dict(width_ratios=[1, 1.3]))
for lv, g in fits.groupby(fits.record // 10):
    ax[0].plot(g.record, g.f_nat, "o", ms=3, label=f"level {lv+1} ({g.phi_max_deg.mean():.1f}$^\\circ$)")
ax[0].set(xlabel="Exp1 recording", ylabel=r"fitted $f_\mathrm{nat}$ / Hz", title="(a) natural frequency per recording")
ax[0].legend(fontsize=6, loc="upper right", handletextpad=0.2, borderpad=0.3, labelspacing=0.25)
held = list(range(40, 50)); n = int(0.2 * fs); rng = np.random.default_rng(2)
nm = NoiseModel(Z, range(40), fs)
for W, lab, st in [(np.stack([Z[f"r{i}"][:, :n] for i in held]), "real residual, held-out level 5", "-"),
                   (nm.sample(60, n, rng, "realistic"), "realistic noise model", "--"),
                   (nm.sample(60, n, rng, "white"), "band-limited white noise", ":")]:
    f, P = welch(W[:, 0], fs, nperseg=n, window="hann", axis=-1)
    ax[1].semilogy(f, P.mean(0), st, lw=0.9, label=lab)
ax[1].set(xlim=(600, 1950), ylim=(1e-17, 1e-11), xlabel="frequency / Hz", ylabel=r"PSD, channel 0 / V$^2$ Hz$^{-1}$",
          title="(b) noise model vs. held-out residuals")
ax[1].axvline(810, color="gray", lw=0.6); ax[1].legend(fontsize=6, loc="upper right", borderpad=0.3, labelspacing=0.25)
fig.tight_layout(); fig.savefig("../fig_methods_fits_noise.png", dpi=200)
