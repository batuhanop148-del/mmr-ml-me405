"""Figure for Step 2: median absolute error of the classical baselines vs window length.
Colour = method; line style = signal gain (SNR) in the simulated panel."""
import pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
df = pd.read_csv("../processed/baselines_step2.csv")
col = {"fft": "#1f77b4", "damped": "#ff7f0e", "ode": "#2ca02c"}
lab = {"fft": "FFT peak", "damped": "NLLS, damped sinusoid", "ode": "NLLS, physical model"}
ls = {0.1: ":", 1.0: "-", 10.0: "--"}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
for m in col:
    for g in ls:
        d = df[(df.data == "sim") & (df.gain == g) & (df.method == m)]
        ax[0].plot(d.win_ms, d["median"], ls[g], marker="o", ms=3, color=col[m])
    d = df[(df.data == "exp1") & (df.method == m)]
    ax[1].plot(d.win_ms, d["median"], "-", marker="o", ms=3, color=col[m])
h = [Line2D([], [], color=col[m], label=lab[m]) for m in col] + \
    [Line2D([], [], color="k", ls=ls[g], label=f"gain {g:g}") for g in ls]
ax[0].legend(handles=h, fontsize=6.5, ncol=2)
ax[1].legend(handles=h[:3], fontsize=7)
ax[0].set(yscale="log", xlabel="window length / ms", ylabel="median |error| / Hz", title="Simulated windows (realistic noise)")
ax[1].set(xlabel="window length / ms", title="Real Exp1 windows (vs. pseudo-labels)")
for a in ax: a.set_xticks([16, 25, 50])
fig.tight_layout(); fig.savefig("../fig_step2_baselines.png", dpi=200)
