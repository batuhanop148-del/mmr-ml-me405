"""Residuals (filtered data - fitted model) of all Exp1 recordings (Step 1c).
Saves processed/exp1_residuals.npz with one (3, n_fit) array per recording."""
import sys, h5py, numpy as np, pandas as pd
import fit_mmr as F, mmr_model as m

H5, CSV = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else "processed/exp1_residuals.npz"
with h5py.File(H5, "r") as f:
    data = f["data"][()]; fs = f["sequence/baseFrequency"][()] / f["sequence/decimation"][()]
fits = pd.read_csv(CSV)
out = {}
for r, row in fits.iterrows():
    fit = dict(phi_max=np.deg2rad(row.phi_max_deg), D=row.D, f_nat=row.f_nat, psi=row.psi)
    n = int(row.n_fit)
    y, _ = F.preprocess(data[r].astype(float), fs)
    P, V = F.fitted_trajectory(fit, fs, n)
    s = m.signal_from_state(P, V, [row.Sv0, row.Sv1, row.Sv2], [row.Su0, row.Su1, row.Su2])
    out[f"r{r}"] = y[:, :n] - s
np.savez_compressed(OUT, fs=fs, **out)
print("saved", len(out), "residuals; lengths", min(v.shape[1] for v in out.values()), "-", max(v.shape[1] for v in out.values()))
