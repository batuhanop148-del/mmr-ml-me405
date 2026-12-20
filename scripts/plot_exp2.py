"""Figure of the Exp2 test (Step 5): error vs window length, and level-wise differences at 16 ms."""
import sys, pandas as pd, numpy as np, matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7})
D = sys.argv[1] if len(sys.argv) > 1 else "../results_exp2"
PR = pd.read_csv(f"{D}/per_recording_free.csv")
lab = {"cmp": "comparator (NLLS, ch. 0)", "all": "NLLS, all channels", "fft": "FFT peak",
       "ml_white": "ML, white-noise training", "ml_real": "ML, realistic-noise training"}
col = {"cmp": "#ff7f0e", "all": "#8c564b", "fft": "#1f77b4", "ml_white": "#7f7f7f", "ml_real": "#2ca02c"}
fig, ax = plt.subplots(1, 2, figsize=(5.35, 1.95))
med = PR.groupby("win_ms")[list(lab)].median()
for k in lab:
    ax[0].plot(med.index, med[k], "o-", ms=3, color=col[k], label=lab[k])
ax[0].set(yscale="log", xlabel="window length / ms", ylabel="median |error| / Hz", xticks=[16, 20, 25, 33, 50],
          title="Exp2 (250 recordings)")
ax[0].set_ylim(7e-3, 0.25); ax[0].legend(fontsize=6, loc="upper right", borderpad=0.3, labelspacing=0.25)
g = PR[PR.win_ms == 16].assign(level=lambda x: x.record // 10)
lv = g.groupby("level").apply(lambda x: pd.Series({"H1": (x.cmp - x.ml_real).mean(), "H2": (x.ml_white - x.ml_real).mean()}))
ax[1].plot(lv.index + 1, lv.H1, "o-", ms=3, color="#ff7f0e", label="H1: comparator $-$ ML")
ax[1].plot(lv.index + 1, lv.H2, "s-", ms=3, color="#7f7f7f", label="H2: white $-$ realistic ML")
ax[1].axhline(0.02, ls="--", color="k", lw=0.8); ax[1].text(1, 0.0205, r"$\delta$ = 0.02 Hz", fontsize=6.5, va="bottom")
ax[1].axhline(0, color="0.6", lw=0.6)
ax[1].set(xlabel="Exp2 level (increasing amplitude)", ylabel="level difference $d$ / Hz", title="16 ms, per level")
ax[1].set_ylim(-0.006, 0.045); ax[1].legend(fontsize=6, loc="upper right", borderpad=0.3, labelspacing=0.25)
fig.tight_layout(); fig.savefig(f"{D}/fig_exp2_results.png", dpi=200)
