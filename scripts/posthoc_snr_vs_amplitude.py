"""POST-HOC (exploratory, simulation only): is the ML gain driven by SNR or by deflection amplitude?
Two controlled sweeps at 16 ms with the final models and the realistic noise model (all Exp1 levels):
  (a) SNR sweep : phi fixed at 10 deg, sensitivity gain 0.25 ... 8
  (b) amplitude sweep at constant SNR : phi 5 ... 30 deg with gain = 10 / phi, so that the
      signal level (proportional to phi) and hence the SNR stay about constant
f_nat and D fixed at Exp1-like values; 2000 windows per point; exact labels; 95 % bootstrap
interval of the gain (difference of median absolute errors, windows resampled 400 times).
Usage: python scripts/posthoc_snr_vs_amplitude.py"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
from sklearn.ensemble import HistGradientBoostingRegressor
from noise_model import NoiseModel
from mmr_sim import Simulator, RANGES
import features as FE
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "processed")
tr = np.load(f"{P}/ds_sim_foldfinal_realistic.npz")
m = HistGradientBoostingRegressor(learning_rate=0.05, max_depth=6, max_iter=400, loss="absolute_error",
                                  random_state=0).fit(tr["F"], tr["y"] - tr["f_nlls"])
Z = np.load(f"{P}/exp1_residuals.npz"); fs = float(Z["fs"]); fits = pd.read_csv(f"{P}/exp1_fits.csv")
sens = np.stack([[[r.Sv0, r.Sv1, r.Sv2], [r.Su0, r.Su1, r.Su2]] for r in fits.itertuples()])
nm = NoiseModel(Z, range(50), fs); n = int(round(0.016 * fs)); rows = []; NW = 2000
def run(sweep, phi, gain, seed):
    rg = {**RANGES, "phi_amp_deg": (phi, phi), "gain": (gain, gain), "f_nat": (810.3, 810.6), "D": (5.4, 5.7)}
    X, lab, S = Simulator(fs, nm, sens, ranges=rg).simulate(NW, n, np.random.default_rng(seed))
    out = [FE.window_features(x, fs, 16) for x in X]
    F = np.stack([o[0] for o in out]); fc = np.array([o[1] for o in out]); y = lab["f_inst"]
    snr = np.median(S[:, 0].std(axis=1) / (X[:, 0] - S[:, 0]).std(axis=1))
    ac, am = np.abs(fc - y), np.abs(fc + m.predict(F) - y)
    e_c, e_m = np.median(ac), np.median(am)
    rb = np.random.default_rng(seed + 7); boot = []
    for _ in range(400):
        i = rb.integers(0, NW, NW); boot.append(np.median(ac[i]) - np.median(am[i]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    rows.append(dict(sweep=sweep, phi_deg=phi, gain=gain, snr_ch0=snr, err_cmp=e_c, err_ml=e_m,
                     gain_hz=e_c - e_m, ci_lo=lo, ci_hi=hi, gain_rel=(e_c - e_m) / e_c))
def plot(df, path):
    """Relative ML gain (% of comparator error, 95 % bootstrap interval) for both sweeps."""
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
    fig, ax = plt.subplots(1, 2, figsize=(3.9, 1.65), sharey=True)
    for a, (sw, g) in zip(ax, df.groupby("sweep", sort=False)):
        snr_sweep = sw.startswith("SNR")
        x = g.snr_ch0 if snr_sweep else g.phi_deg
        a.errorbar(x, g.gain_rel * 100, yerr=[(g.gain_hz - g.ci_lo) / g.err_cmp * 100,
                   (g.ci_hi - g.gain_hz) / g.err_cmp * 100], fmt="o-", ms=3, capsize=2)
        a.axhline(0, color="0.6", lw=0.6)
        if snr_sweep:
            a.set_xscale("log"); a.set_xticks([20, 50, 100, 200, 500]); a.set_xticklabels(["20", "50", "100", "200", "500"]); a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set(title=sw, xlabel="SNR, channel 0" if snr_sweep else r"$\varphi_\mathrm{amp}$ / deg")
    ax[0].set_ylabel("ML gain / %")
    fig.tight_layout(); fig.savefig(path, dpi=200)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "--plot-only":
    plot(pd.read_csv(f"{P}/posthoc_snr_vs_amplitude.csv"), f"{P}/../fig_posthoc_snr_vs_amplitude.png"); sys.exit()
for i, g in enumerate((0.25, 0.5, 1, 2, 4, 8)): run("SNR (phi = 10 deg)", 10.0, g, 100 + i)
for i, ph in enumerate((5, 10, 15, 20, 25, 30)): run("amplitude (constant SNR)", float(ph), 10.0 / ph, 200 + i)
df = pd.DataFrame(rows); df.to_csv(f"{P}/posthoc_snr_vs_amplitude.csv", index=False)
print(df.round(4).to_string(index=False))
plot(df, f"{P}/../fig_posthoc_snr_vs_amplitude.png")
