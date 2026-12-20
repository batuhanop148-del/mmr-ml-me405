"""Step 2: errors of the classical baselines.
(a) simulated windows, realistic noise, fixed gains 0.1 / 1 / 10 (SNR), 16/25/50 ms
(b) real Exp1 windows (all 50 recordings) against the pseudo-labels.
The ODE fit is slow (0.5-3.6 s per window), so it runs on subsets."""
import sys, time, h5py, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from noise_model import NoiseModel
from mmr_sim import Simulator, RANGES
from real_windows import cut_windows, fit_from_row
import baselines as B

H5 = "/mnt/user-data/uploads/Exp1_MMRS.h5"
with h5py.File(H5) as f:
    DATA = f["data"][()]; FS = f["sequence/baseFrequency"][()] / f["sequence/decimation"][()]
FITS = pd.read_csv("../processed/exp1_fits.csv")
Z = np.load("../processed/exp1_residuals.npz")
SENS = np.stack([[[r.Sv0, r.Sv1, r.Sv2], [r.Su0, r.Su1, r.Su2]] for r in FITS.itertuples()])
METHODS = {"fft": B.fft_peak, "damped": B.nlls_damped, "ode": B.nlls_ode}
LENGTHS = (16, 25, 50)

def evaluate(job):
    name, X, y = job
    t0 = time.time(); est = np.array([METHODS[name](x, FS) for x in X])
    return est - y, (time.time() - t0) / len(X)

def summary(err):
    a = np.abs(err)
    return dict(median=np.median(a), p90=np.percentile(a, 90), fail10=np.mean(a > 10))

if __name__ == "__main__":
    nm = NoiseModel(Z, range(50), FS)
    rows, jobs, meta = [], [], []
    rng = np.random.default_rng(10)
    for g in (0.1, 1.0, 10.0):
        sim = Simulator(FS, nm, SENS, ranges={**RANGES, "gain": (g, g)})
        for ms in LENGTHS:
            n = int(round(ms * 1e-3 * FS))
            X, lab, _ = sim.simulate(300, n, rng)
            for name in METHODS:
                k = 300 if name != "ode" else (60 if ms < 50 else 24)
                jobs.append((name, X[:k], lab["f_inst"][:k])); meta.append(("sim", g, ms, name))
    for ms in LENGTHS:
        Xs, ys = [], []
        for r, row in FITS.iterrows():
            X, y, _ = cut_windows(DATA[r].astype(float), fit_from_row(row), FS, ms * 1e-3, 0.02)
            Xs.append(X); ys.append(y)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        for name in METHODS:
            sel = slice(None) if name != "ode" else slice(None, None, max(1, len(y) // (60 if ms < 50 else 24)))
            jobs.append((name, X[sel], y[sel])); meta.append(("exp1", 1.0, ms, name))
    with ProcessPoolExecutor(max_workers=2) as ex:
        results = list(ex.map(evaluate, jobs))
    for (src, g, ms, name), (err, dt), job in zip(meta, results, jobs):
        rows.append(dict(data=src, gain=g, win_ms=ms, method=name, n=len(err), s_per_window=dt, **summary(err)))
    df = pd.DataFrame(rows); df.to_csv("../processed/baselines_step2.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
