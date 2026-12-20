"""Leave-one-level-out check of the noise model (Step 1c): build the model
from 4 levels, compare synthetic noise with real residual windows of the
held-out level (variance per channel, channel correlation, ch0 spectrum)."""
import numpy as np, matplotlib.pyplot as plt
from scipy.signal import welch
from noise_model import NoiseModel
Z = np.load("../processed/exp1_residuals.npz"); fs = float(Z["fs"])
n = int(0.05 * fs); rng = np.random.default_rng(1); NW = 400

def real_windows(ids):
    out = []
    for _ in range(NW):
        r = Z[f"r{rng.choice(ids)}"]; s = rng.integers(0, r.shape[1] - n)
        out.append(r[:, s:s + n])
    return np.stack(out)

def corr(W):  # mean channel correlation matrix over windows
    return np.mean([np.corrcoef(w) for w in W], 0)

def psd(W, c=0):
    f, P = welch(W[:, c], fs, nperseg=1024, axis=-1); return f, P.mean(0)

rows = []
for L in range(5):
    held = list(range(10 * L, 10 * L + 10)); cal = [i for i in range(50) if i not in held]
    nm = NoiseModel(Z, cal, fs)
    Wr, Wn, Ww = real_windows(held), nm.sample(NW, n, rng, "realistic"), nm.sample(NW, n, rng, "white")
    sr, sn, sw = [W.std(-1).mean(0) for W in (Wr, Wn, Ww)]
    cr, cn, cw = corr(Wr), corr(Wn), corr(Ww)
    f, Pr = psd(Wr); _, Pn = psd(Wn); _, Pw = psd(Ww)
    band = (f > 650) & (f < 1950)
    lerr = lambda P: np.median(np.abs(np.log10(P[band] / Pr[band])))
    print(f"held-out level {L+1}: std ratio synth/real realistic {np.round(sn/sr,2)} white {np.round(sw/sr,2)} | "
          f"corr(ch1,ch2) real {cr[1,2]:.2f} realistic {cn[1,2]:.2f} white {cw[1,2]:.2f} | "
          f"median |log10 PSD ratio| ch0 realistic {lerr(Pn):.2f} white {lerr(Pw):.2f}")
    if L == 4:
        fig, ax = plt.subplots(figsize=(6.5, 3))
        for P, lab, st in [(Pr, "real residual (held-out level 5)", "-"), (Pn, "realistic noise model", "--"), (Pw, "band-limited white noise", ":")]:
            ax.semilogy(f, P, st, lw=1, label=lab)
        ax.set(xlim=(550, 2050), xlabel="frequency / Hz", ylabel=r"PSD, channel 0 / V$^2$Hz$^{-1}$")
        ax.axvline(810, color="gray", lw=0.6); ax.text(815, ax.get_ylim()[1]*0.3, "MMR", fontsize=7, color="gray")
        ax.legend(fontsize=7); fig.tight_layout(); fig.savefig("../fig_step1c_noise_psd.png", dpi=200)
