"""
run_exp2.py -- The complete, pre-registered final test (Step 4), in one script.

Usage (from the scripts/ folder):
    python run_exp2.py <test.h5> <output folder> [--dry-run]
  --dry-run : run the identical pipeline on Exp1 to check the code end to end
              (results are NOT a test; Exp1 was used for calibration).

Steps (see preregistration.md, section B, version 2):
  1. Label fits (free) on every recording, with diagnostics.
  2. Constrained label fits: f_nat and D fixed to the MEDIAN of the free fits.
  3. Windows of 16/20/25/33/50 ms, hop 10 ms, inside each fit window; labels from
     both fits at every window centre. No window is dropped.
  4. Estimators: comparator (channel-0 NLLS + FFT fallback), ML_real, ML_white,
     all-channel NLLS, FFT; physical-model NLLS on every 10th 16-ms window.
  5. Per-recording median |error|, per-level (r // 10) mean differences.
  6. Three-outcome decision at delta = 0.02 Hz for H1 and H2 at 16 ms (primary,
     free labels); the same with constrained labels (a result is claimed only if
     both agree); secondary lengths with Holm; H1 vs all-channel NLLS; direction
     tests (delta = 0); level trend (Spearman).
  7. Sensitivity analysis excluding recordings with a failed label fit.
  8. Label diagnostics: s2 (label shift free vs constrained) per length; figure.
  9. Simulated test set with exact labels (2400 windows per length, seed 999).
"""
import sys, os, json, time, h5py, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import fit_mmr as F, mmr_model as m, baselines as B, features as FE, stats_tests as S
from real_windows import cut_windows
from noise_model import NoiseModel
from mmr_sim import Simulator

# ------------------------------------------------------------------ settings
H5, OUT = sys.argv[1], sys.argv[2]
DRY = "--dry-run" in sys.argv
PROC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "processed")
LENGTHS = (16, 20, 25, 33, 50)
PRIMARY_MS, HOP_S, DELTA, PER_LEVEL = 16, 0.010, 0.02, 10
ODE_EVERY = 10
os.makedirs(OUT, exist_ok=True)
with h5py.File(H5, "r") as f:
    DATA = f["data"][()]
    FS = f["sequence/baseFrequency"][()] / f["sequence/decimation"][()]
NREC = DATA.shape[0]
log = open(os.path.join(OUT, "log.txt"), "w")
def say(*a):
    msg = " ".join(str(x) for x in a); print(msg, flush=True); log.write(msg + "\n"); log.flush()


def gbm_real():   # selected on the realistic-noise CV (preregistration A2)
    return HistGradientBoostingRegressor(learning_rate=0.05, max_depth=6, max_iter=400,
                                         loss="absolute_error", random_state=0)


def rf_white():   # selected on the white-noise CV with the same rule (preregistration v2)
    return RandomForestRegressor(n_estimators=200, min_samples_leaf=20, n_jobs=2, random_state=0)


# ------------------------------------------------------------ 1-2) label fits
def fit_one(args):
    r, fix = args
    try:
        res = F.fit_record(DATA[r].astype(float), FS, **(fix or {}))
        y, _ = F.preprocess(DATA[r].astype(float), FS)
        n = res["n_fit"]
        P, V = F.fitted_trajectory(res, FS, n)
        s = m.signal_from_state(P, V, res["Sv"], res["Su"])
        rel = np.std(y[0, :n] - s[0]) / np.std(y[0, :n])
        th = np.array([res["phi_max"], res["D"], res["f_nat"]])
        at_bound = bool(res["phi_max"] < 1e-6 or res["phi_max"] > np.pi / 2 - 1e-6 or res["D"] < 1e-3 + 1e-9)
        return dict(record=r, ok=True, success=bool(res["success"]), phi_max_deg=np.rad2deg(res["phi_max"]),
                    D=res["D"], f_nat=res["f_nat"], psi=res["psi"], n_fit=int(n), rel_resid_ch0=rel,
                    at_bound=at_bound, error="")
    except Exception as e:                                   # a failed label fit is recorded, not hidden
        return dict(record=r, ok=False, success=False, error=repr(e)[:200])


def fit_all(fix=None):
    with ProcessPoolExecutor(max_workers=2) as ex:
        return pd.DataFrame(list(ex.map(fit_one, [(r, fix) for r in range(NREC)])))


def label_failed(row):
    """Sensitivity-analysis exclusion rule (preregistration v2, B8)."""
    return (not row.ok) or (not row.success) or row.rel_resid_ch0 > 0.10 or row.phi_max_deg < 2.0 \
        or row.at_bound or not (790.0 <= row.f_nat <= 830.0)


# ------------------------------------------------------- 3-4) windows + estimators
def windows_one(args):
    r, free, con = args
    rows = []
    if not free["ok"]:
        return rows
    fd = dict(phi_max=np.deg2rad(free["phi_max_deg"]), D=free["D"], f_nat=free["f_nat"], psi=free["psi"], n_fit=free["n_fit"])
    cd = dict(phi_max=np.deg2rad(con["phi_max_deg"]), D=con["D"], f_nat=con["f_nat"], psi=con["psi"], n_fit=con["n_fit"]) if con["ok"] else None
    for ms in LENGTHS:
        X, y_free, centres = cut_windows(DATA[r].astype(float), fd, FS, ms * 1e-3, HOP_S)
        if cd is not None:
            P, V = F.fitted_trajectory(cd, FS, cd["n_fit"])
            y_con = m.instantaneous_frequency(P, V, cd["f_nat"])[np.minimum(centres, cd["n_fit"] - 1)]
        else:
            y_con = np.full(len(y_free), np.nan)
        for w, (x, yf, yc) in enumerate(zip(X, y_free, y_con)):
            feats, f_cmp, f_mains, f_fft = FE.window_features(x, FS, ms)
            f_all = B.nlls_damped(x, FS)
            f_ode = B.nlls_ode(x, FS) if (ms == PRIMARY_MS and w % ODE_EVERY == 0) else np.nan
            rows.append(dict(record=r, win_ms=ms, w=w, y_free=yf, y_con=yc, f_cmp=f_cmp, f_all=f_all,
                             f_fft=f_fft, f_ode=f_ode, **{f"F{i}": v for i, v in enumerate(feats)}))
    return rows


# --------------------------------------------------------------- 5-6) tests
METHODS = ["cmp", "ml_real", "ml_white", "all", "fft", "ode"]


def per_recording(W, label):
    out = []
    for (r, ms), g in W.groupby(["record", "win_ms"]):
        row = dict(record=r, win_ms=ms)
        for mth in METHODS:
            e = (g[f"f_{mth}"] - g[label]).abs().dropna()
            row[mth] = e.median() if len(e) else np.nan
        out.append(row)
    return pd.DataFrame(out)


def level_diff(PR, A, B_, ms):
    g = PR[PR.win_ms == ms].dropna(subset=[A, B_])
    g = g.assign(level=g.record // PER_LEVEL, d=g[A] - g[B_])
    return g.groupby("level")["d"].mean()


def all_tests(PR, tag):
    res = []
    for hyp, A, B_ in [("H1", "cmp", "ml_real"), ("H2", "ml_white", "ml_real"), ("H1_vs_allch", "all", "ml_real")]:
        lengths = (PRIMARY_MS,) if hyp == "H1_vs_allch" else LENGTHS
        rows = []
        for ms in lengths:
            d = level_diff(PR, A, B_, ms)
            r = S.three_outcome(d.values, DELTA)
            rho, p_rho = spearmanr(d.index, d.values) if len(d) > 2 else (np.nan, np.nan)
            rows.append(dict(labels=tag, hyp=hyp, win_ms=ms, **r, spearman_level=rho, p_spearman=p_rho))
        if len(rows) > 1:                                     # Holm over the 4 secondary lengths
            sec = [x for x in rows if x["win_ms"] != PRIMARY_MS]
            for key in ("p_vs_delta", "p_equivalence", "p_direction"):
                for x, a in zip(sec, S.holm([x[key] for x in sec])):
                    x[key + "_holm"] = a
        res += rows
    return res


# ------------------------------------------------------------------- main
if __name__ == "__main__":
    t0 = time.time()
    say(f"run_exp2.py on {H5} ({NREC} recordings, fs {FS:.1f} Hz), dry run: {DRY}")
    free = fit_all(); free.to_csv(os.path.join(OUT, "label_fits_free.csv"), index=False)
    ok = free[free.ok]
    fix = dict(fix_f_nat=float(ok.f_nat.median()), fix_D=float(ok.D.median()))
    say(f"free fits: {int(free.ok.sum())}/{NREC} ok; constrained at f_nat {fix['fix_f_nat']:.3f} Hz, D {fix['fix_D']:.3f} 1/s  [{time.time()-t0:.0f} s]")
    con = fit_all(fix); con.to_csv(os.path.join(OUT, "label_fits_constrained.csv"), index=False)
    free["label_failed"] = free.apply(label_failed, axis=1)
    say(f"label fits failing the sensitivity rule: {int(free.label_failed.sum())} "
        f"(per level: {free.groupby(free.record // PER_LEVEL).label_failed.sum().to_dict()})  [{time.time()-t0:.0f} s]")

    with ProcessPoolExecutor(max_workers=2) as ex:
        W = pd.DataFrame([x for rows in ex.map(windows_one, [(r, free.iloc[r].to_dict(), con.iloc[r].to_dict())
                                                               for r in range(NREC)]) for x in rows])
    Fm = W[[f"F{i}" for i in range(len(FE.NAMES))]].values
    tr = np.load(os.path.join(PROC, "ds_sim_foldfinal_realistic.npz"))
    tw = np.load(os.path.join(PROC, "ds_sim_foldfinal_white.npz"))
    m_real = gbm_real().fit(tr["F"], tr["y"] - tr["f_nlls"])
    m_white = rf_white().fit(tw["F"], tw["y"] - tw["f_nlls"])
    say(f"final models: GBM real ({m_real.n_iter_} iterations), RF white (leaf 20)")
    W["f_ml_real"] = W.f_cmp + m_real.predict(Fm)
    W["f_ml_white"] = W.f_cmp + m_white.predict(Fm)
    W.to_csv(os.path.join(OUT, "windows.csv.gz"), index=False)
    say(f"windows: {len(W)} ({W.groupby('win_ms').size().to_dict()}); comparator fallback used in "
        f"{int(W.F3.sum())} windows  [{time.time()-t0:.0f} s]")

    results = []
    for tag, lab in (("free", "y_free"), ("constrained", "y_con")):
        PR = per_recording(W, lab); PR.to_csv(os.path.join(OUT, f"per_recording_{tag}.csv"), index=False)
        results += all_tests(PR, tag)
        keep = free.loc[~free.label_failed, "record"]
        results += all_tests(PR[PR.record.isin(keep)], tag + "_excl")
    R = pd.DataFrame(results); R.to_csv(os.path.join(OUT, "tests.csv"), index=False)

    prim = R[(R.win_ms == PRIMARY_MS) & R.hyp.isin(["H1", "H2"]) & R.labels.isin(["free", "constrained"])]
    for hyp in ("H1", "H2"):
        o = prim[prim.hyp == hyp].set_index("labels")
        claim = o.loc["free", "outcome"] if o.loc["free", "outcome"] == o.loc["constrained", "outcome"] else "inconclusive (label-dependent)"
        say(f"PRIMARY {hyp}: free-label outcome '{o.loc['free','outcome']}', constrained '{o.loc['constrained','outcome']}' -> claim: {claim}")
        say(f"   HL {o.loc['free','hl']:.4f} Hz, 90 % interval [{o.loc['free','lower']:.4f}, {o.loc['free','upper']:.4f}], "
            f"direction p {o.loc['free','p_direction']:.3g}")

    # 8) label diagnostics: s2 per length (reported; not used as delta)
    s2 = {}
    for ms in LENGTHS:
        g = W[W.win_ms == ms].assign(sh=lambda x: x.y_con - x.y_free).groupby("record").sh.median()
        s2[ms] = float(g.groupby(g.index // PER_LEVEL).mean().abs().max())
    say(f"label shift s2 per length (max |level mean|): {json.dumps({k: round(v, 4) for k, v in s2.items()})}")
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    for a, col, lab in zip(ax, ["phi_max_deg", "f_nat", "rel_resid_ch0"], [r"$\varphi_{max}$ / deg", r"$f_{nat}$ / Hz", "rel. residual ch0"]):
        a.plot(free.record, free[col], ".", ms=3); a.set(xlabel="recording", ylabel=lab)
        for k in range(0, NREC, PER_LEVEL): a.axvline(k - 0.5, color="0.9", lw=0.5, zorder=0)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "label_fits.png"), dpi=200)

    # 9) simulated test set with exact labels
    Z = np.load(os.path.join(PROC, "exp1_residuals.npz")); fits = pd.read_csv(os.path.join(PROC, "exp1_fits.csv"))
    sens = np.stack([[[r.Sv0, r.Sv1, r.Sv2], [r.Su0, r.Su1, r.Su2]] for r in fits.itertuples()])
    sim = Simulator(FS, NoiseModel(Z, range(50), FS), sens); rng = np.random.default_rng(999); simrows = []
    for ms in LENGTHS:
        X, lab, _ = sim.simulate(2400, int(round(ms * 1e-3 * FS)), rng)
        out = [FE.window_features(x, FS, ms) for x in X]
        Fs = np.stack([o[0] for o in out]); fc = np.array([o[1] for o in out]); y = lab["f_inst"]
        for name, f in [("cmp", fc), ("ml_real", fc + m_real.predict(Fs)), ("ml_white", fc + m_white.predict(Fs))]:
            simrows.append(dict(win_ms=ms, method=name, median_abs_err=float(np.median(np.abs(f - y)))))
    pd.DataFrame(simrows).to_csv(os.path.join(OUT, "sim_test.csv"), index=False)
    say(pd.DataFrame(simrows).pivot(index="win_ms", columns="method", values="median_abs_err").round(4).to_string())
    say(f"done in {time.time()-t0:.0f} s")
