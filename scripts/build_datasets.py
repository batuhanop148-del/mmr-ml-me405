"""Step 3: build feature datasets.
Simulated training sets: one per cross-validation fold (noise model from the 4
calibration levels) plus one 'final' set (noise from all 5 levels), each with
realistic and white noise; 5 window lengths x N_PER windows.
Real Exp1 windows: all recordings, windows every 10 ms inside the fit window.
Output: processed/ds_<name>.npz with F (features), y (label), f_nlls, f_mains,
f_fft, win_ms, and for real data the recording index."""
import os, sys, time, h5py, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from noise_model import NoiseModel
from mmr_sim import Simulator
from real_windows import cut_windows, fit_from_row
import features as FE
if os.environ.get('FEATURES') == 'allch':
    import features_allch as FE

H5 = "/mnt/user-data/uploads/Exp1_MMRS.h5"
LENGTHS = (16, 20, 25, 33, 50)
N_PER = int(sys.argv[1]) if len(sys.argv) > 1 else 2400
with h5py.File(H5) as f:
    DATA = f["data"][()]; FS = f["sequence/baseFrequency"][()] / f["sequence/decimation"][()]
FITS = pd.read_csv("../processed/exp1_fits.csv")
SENS = np.stack([[[r.Sv0, r.Sv1, r.Sv2], [r.Su0, r.Su1, r.Su2]] for r in FITS.itertuples()])

def feats(X, ms):
    out = [FE.window_features(x, FS, ms) for x in X]
    return (np.stack([o[0] for o in out]), np.array([o[1] for o in out]),
            np.array([o[2] for o in out]), np.array([o[3] for o in out]))

def sim_job(fold):
    t0 = time.time()
    cal = [i for i in range(50) if fold == "final" or i // 10 != fold]
    nm = NoiseModel(np.load("../processed/exp1_residuals.npz"), cal, FS)
    seed = 100 + (5 if fold == "final" else fold)
    for noise in os.environ.get("NOISES", "realistic,white").split(","):
        if os.path.exists(f"../processed/ds{os.environ.get('DS_TAG', '')}_sim_fold{fold}_{noise}.npz"):
            continue                              # already built in an earlier run
        rng = np.random.default_rng(seed + (0 if noise == "realistic" else 1000))
        sim = Simulator(FS, nm, SENS[cal])
        parts = []
        for ms in LENGTHS:
            X, lab, _ = sim.simulate(N_PER, int(round(ms * 1e-3 * FS)), rng, noise=noise)
            F, fn, fm, ff = feats(X, ms)
            parts.append((F, lab["f_inst"], fn, fm, ff, np.full(N_PER, ms)))
        cat = [np.concatenate(z) for z in zip(*parts)]
        np.savez_compressed(f"../processed/ds{os.environ.get('DS_TAG', '')}_sim_fold{fold}_{noise}.npz", F=cat[0], y=cat[1],
                            f_nlls=cat[2], f_mains=cat[3], f_fft=cat[4], win_ms=cat[5])
    return f"fold {fold}: {time.time()-t0:.0f} s"

def real_job(r):
    row = FITS.iloc[r]; out = []
    for ms in LENGTHS:
        X, y, _ = cut_windows(DATA[r].astype(float), fit_from_row(row), FS, ms * 1e-3, 0.01)
        F, fn, fm, ff = feats(X, ms)
        out.append((F, y, fn, fm, ff, np.full(len(y), ms), np.full(len(y), r)))
    return out

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as ex:
        for msg in ex.map(sim_job, [int(x) if x.isdigit() else x for x in os.environ.get("FOLDS", "0,1,2,3,4,final").split(",")]):
            print(msg, flush=True)
        parts = [p for rec in ex.map(real_job, range(50)) for p in rec]
    cat = [np.concatenate(z) for z in zip(*parts)]
    np.savez_compressed(f"../processed/ds{os.environ.get('DS_TAG', '')}_exp1.npz", F=cat[0], y=cat[1], f_nlls=cat[2],
                        f_mains=cat[3], f_fft=cat[4], win_ms=cat[5], record=cat[6])
    print("exp1 windows:", len(cat[1]), flush=True)
