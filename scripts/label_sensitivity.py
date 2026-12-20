"""
label_sensitivity.py -- How much do the pseudo-labels depend on the
inconsistent f_nat and D? (Step 1b, option (a))

For every Exp1 recording:
  free fit        : f_nat and D fitted per recording (processed/exp1_fits.csv)
  constrained fit : f_nat and D fixed to their means over all 50 recordings,
                    only phi_max and psi (and the sensitivities) fitted
Then the instantaneous-frequency label is computed at the centre of every
16 ms window inside the fit window (hop 4 ms) from both fits. The difference
between the two labels estimates the label uncertainty caused by the
model's inconsistency. The residual of the constrained fit shows whether the
data can tell the two fits apart.

Usage: python scripts/label_sensitivity.py raw/Exp1_MMRS.h5 processed/exp1_fits.csv
"""
import sys, h5py, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import fit_mmr as F
import mmr_model as m

H5 = sys.argv[1] if len(sys.argv) > 1 else "raw/Exp1_MMRS.h5"
CSV = sys.argv[2] if len(sys.argv) > 2 else "processed/exp1_fits.csv"
OUT = sys.argv[3] if len(sys.argv) > 3 else "processed/exp1_label_sensitivity.csv"
WIN, HOP = 0.016, 0.004                       # window length and hop [s]

with h5py.File(H5, "r") as f:
    DATA = f["data"][()]
    FS = f["sequence/baseFrequency"][()] / f["sequence/decimation"][()]
FREE = pd.read_csv(CSV)
F_NAT_FIX, D_FIX = FREE["f_nat"].mean(), FREE["D"].mean()


def labels(fit, n, centres):
    P, V = F.fitted_trajectory(fit, FS, n)
    return m.instantaneous_frequency(P, V, fit["f_nat"])[centres]


def rel_resid_ch0(fit, rec):
    y, _ = F.preprocess(rec, FS)
    y = y[0, :fit["n_fit"]]
    P, V = F.fitted_trajectory(fit, FS, fit["n_fit"])
    s = m.signal_from_state(P, V, fit["Sv"], fit["Su"])[0]
    return np.std(y - s) / np.std(y)


def one(r):
    rec = DATA[r].astype(float)
    row = FREE.iloc[r]
    free = dict(phi_max=np.deg2rad(row.phi_max_deg), D=row.D, f_nat=row.f_nat,
                psi=row.psi, n_fit=int(row.n_fit),
                Sv=np.array([row.Sv0, row.Sv1, row.Sv2]),
                Su=np.array([row.Su0, row.Su1, row.Su2]))
    con = F.fit_record(rec, FS, fix_D=D_FIX, fix_f_nat=F_NAT_FIX)
    n = free["n_fit"]
    w, h = int(WIN * FS), int(HOP * FS)
    centres = np.arange(w // 2, n - w // 2, h)
    d = labels(con, n, centres) - labels(free, n, centres)
    return dict(record=r, level=r // 10, n_windows=len(centres),
                label_diff_median=np.median(d), label_diff_absmax=np.abs(d).max(),
                phi_max_free_deg=row.phi_max_deg, phi_max_con_deg=np.rad2deg(con["phi_max"]),
                rel_resid_free=rel_resid_ch0(free, rec), rel_resid_con=rel_resid_ch0(con, rec))


if __name__ == "__main__":
    # regression check: the edited fit_record must reproduce the stored free fit
    chk = F.fit_record(DATA[0].astype(float), FS)
    print(f"regression check rec0: f_nat {chk['f_nat']:.3f} (stored {FREE.f_nat[0]:.3f})")
    print(f"fixed values: f_nat = {F_NAT_FIX:.3f} Hz, D = {D_FIX:.3f} 1/s")
    with ProcessPoolExecutor(max_workers=2) as ex:
        df = pd.DataFrame(list(ex.map(one, range(DATA.shape[0]))))
    df.to_csv(OUT, index=False)
    print(df.groupby("level")[["label_diff_median", "label_diff_absmax",
                               "rel_resid_free", "rel_resid_con"]].mean().round(4))
    print("overall max |label difference|: %.4f Hz" % df.label_diff_absmax.max())
