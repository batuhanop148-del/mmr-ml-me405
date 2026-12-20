"""Fit all Exp1 recordings and save parameters + quality metrics (Step 1b)."""
import sys, h5py, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import fit_mmr as F

PATH = sys.argv[1] if len(sys.argv) > 1 else "raw/Exp1_MMRS.h5"
OUT = sys.argv[2] if len(sys.argv) > 2 else "processed/exp1_fits.csv"

with h5py.File(PATH, "r") as f:
    DATA = f["data"][()]
    FS = f["sequence/baseFrequency"][()] / f["sequence/decimation"][()]

def one(r):
    res = F.fit_record(DATA[r].astype(float), FS)
    y, _ = F.preprocess(DATA[r].astype(float), FS)
    y = y[:, :res["n_fit"]]
    import mmr_model as m
    P, V = F.fitted_trajectory(res, FS, res["n_fit"])
    model = m.signal_from_state(P, V, res["Sv"], res["Su"])
    rel = np.std(y - model, axis=1) / np.std(y, axis=1)   # relative residual per channel
    row = dict(record=r, phi_max_deg=np.rad2deg(res["phi_max"]), D=res["D"],
               f_nat=res["f_nat"], psi=res["psi"], t0=res["t0"], n_fit=res["n_fit"],
               r2=res["r2"], rel_resid_ch0=rel[0], rel_resid_ch1=rel[1],
               rel_resid_ch2=rel[2], success=res["success"], nfev=res["nfev"])
    for c in range(3):
        row[f"Sv{c}"], row[f"Su{c}"] = res["Sv"][c], res["Su"][c]
    return row

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=2) as ex:
        rows = list(ex.map(one, range(DATA.shape[0])))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    print(df[["record", "phi_max_deg", "D", "f_nat", "r2", "rel_resid_ch0", "success"]].round(3).to_string())
