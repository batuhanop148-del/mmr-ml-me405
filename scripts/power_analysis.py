"""Step 3b: power of the pre-registered tests, estimated from the Exp1 cross-validation.
Run after train_cv.py realistic and train_cv.py white."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import stats_tests as S

cv = pd.read_csv("../processed/cv_realistic.csv")
sel = cv[~cv.model.isin(["nlls (H1 comparator)", "fft", "nlls+mains"])].groupby(["model", "params"])["16ms"].mean().idxmin()
print("selected model:", sel)
R = pd.read_csv("../processed/cv_realistic_per_recording.csv")
W = pd.read_csv("../processed/cv_white_per_recording.csv")

def recs(df, model, params, ms):
    p = "" if pd.isna(params) else params
    x = df[(df.model == model) & (df.params.fillna("") == p) & (df.win_ms == ms)].set_index("record")["med_abs_err"]
    return x.sort_index()

rows, curves = [], {}
for hyp, A, B in [("H1", ("nlls (H1 comparator)", "", R), (sel[0], sel[1], R)),
                  ("H2", (sel[0], sel[1], W), (sel[0], sel[1], R))]:
    for ms in (16, 20, 25, 33, 50):
        a, b = recs(A[2], A[0], A[1], ms), recs(B[2], B[0], B[1], ms)
        d_rec = (a - b).values; lev = a.index.values // 10
        lev_means = [d_rec[lev == k].mean() for k in np.unique(lev)]
        row = dict(hyp=hyp, win_ms=ms, mean_diff=d_rec.mean(), hl_level=S.walsh_hl(lev_means),
                   min_level=min(lev_means), max_level=max(lev_means), frac_rec_positive=(d_rec > 0).mean())
        if ms == 16:
            row["power_delta0.02"] = S.power(d_rec, lev, 0.02)
            row["power_delta0"] = S.power(d_rec, lev, 0.0)
            shifts = np.arange(-0.02, 0.041, 0.005)
            curves[hyp] = (S.walsh_hl(lev_means) + shifts, [S.power(d_rec, lev, 0.02, shift=s, n_sim=600) for s in shifts])
        rows.append(row)
df = pd.DataFrame(rows); df.to_csv("../processed/power_analysis.csv", index=False)
pd.set_option("display.width", 200); print(df.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(5, 3))
for hyp, (x, y) in curves.items():
    ax.plot(x, y, "o-", ms=3, label=hyp)
ax.axvline(0.02, color="gray", ls="--", lw=0.8); ax.axhline(0.8, color="gray", ls=":", lw=0.8)
ax.set(xlabel="typical (HL) level difference / Hz", ylabel="power (25 levels, $\\delta$ = 0.02 Hz)")
ax.legend(); fig.tight_layout(); fig.savefig("../fig_power.png", dpi=200)
