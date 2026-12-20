"""Figure: fitted parameters of all Exp1 recordings, grouped by excitation level."""
import pandas as pd, numpy as np, matplotlib.pyplot as plt, sys
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "processed/exp1_fits.csv")
df["level"] = df["record"] // 10          # 5 levels x 10 repetitions (Exp1)
print(df.groupby("level")[["phi_max_deg", "f_nat", "D", "rel_resid_ch0"]].agg(["mean", "std"]).round(3))
fig, ax = plt.subplots(1, 3, figsize=(10, 3))
for k, (col, lab) in enumerate([("phi_max_deg", r"$\varphi_{max}$ / deg"),
                                ("f_nat", r"$f_{nat}$ / Hz"), ("D", r"$D$ / s$^{-1}$")]):
    for lv, g in df.groupby("level"):
        ax[k].plot(g["record"], g[col], "o", ms=3, label=f"level {lv+1}")
    ax[k].set(xlabel="Exp1 recording index", ylabel=lab)
ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig("fig_step1b_exp1_fits.png", dpi=200)
