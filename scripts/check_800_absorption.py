"""Does the model fit absorb part of the 800 Hz mains harmonic? Compare each
harmonic's amplitude in the fit-window residual with its amplitude in the
late part of the same recording (1.2-1.9 s), where the MMR is weak and the
long span (0.7 s, resolution ~1.4 Hz) separates 800 Hz from the MMR."""
import h5py, numpy as np, pandas as pd, fit_mmr as F
Z = np.load("../processed/exp1_residuals.npz"); fs = float(Z["fs"])
with h5py.File("/mnt/user-data/uploads/Exp1_MMRS.h5") as f: data = f["data"][()]
fits = pd.read_csv("../processed/exp1_fits.csv")
H = [650, 750, 800, 850, 950]

def amps(x, t, extra_f=None):
    cols = []
    for h in H: cols += [np.cos(2*np.pi*h*t), np.sin(2*np.pi*h*t)]
    if extra_f is not None:      # MMR as slowly varying sinusoid (amplitude + linear trend)
        for g in (np.ones_like(t), t - t.mean()):
            cols += [g*np.cos(2*np.pi*extra_f*t), g*np.sin(2*np.pi*extra_f*t)]
    A = np.stack(cols, 1); c, *_ = np.linalg.lstsq(A, x, rcond=None)
    return np.hypot(c[0:2*len(H):2], c[1:2*len(H):2]), np.sum((x - A@c)**2)

ratio = []
for r in range(0, 50, 5):
    res = Z[f"r{r}"][0]; t0 = fits.t0[r]
    a_res, _ = amps(res, t0 + np.arange(len(res))/fs)
    y, t = F.preprocess(data[r].astype(float), fs)
    s = (t > 1.2) & (t < 1.9); ys, ts = y[0, s], t[s]
    best = min((amps(ys, ts, g) for g in np.arange(809, 813, 0.02)), key=lambda z: z[1])
    ratio.append(a_res / best[0])
ratio = np.array(ratio)
for i, h in enumerate(H):
    print(f"{h} Hz: residual/tail amplitude ratio, median {np.median(ratio[:, i]):.2f}  (range {ratio[:, i].min():.2f}-{ratio[:, i].max():.2f})")
