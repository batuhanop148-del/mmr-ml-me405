"""
importance_analysis.py -- What does the correction model rely on? (Step 3c)

Two complementary measurements on the leave-one-level-out CV (16 ms score:
mean over held-out recordings of the per-recording median |error|):

1. Permutation importance: for the model trained on the full feature set,
   one feature at a time is shuffled across the held-out real windows and the
   increase of the CV error is recorded (5 shuffles, averaged over folds).
   Shuffling breaks the link between that feature and the target while
   keeping its distribution. Correlated features can stand in for each
   other, so a feature can look unimportant even if its information is used.
2. Ablation: the model is retrained without a feature (or group) and the CV
   error is compared with the full model. This captures whether the
   information is needed at all, including what correlated features carry.

Usage: python scripts/importance_analysis.py <dataset tag> <model>
  tag   : ''  (current: channel-0 comparator)  or  '_allch' (original all-channel comparator)
  model : rf | gbm
"""
import sys, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
import features as FE

TAG = sys.argv[1] if len(sys.argv) > 1 else ""
MODEL = sys.argv[2] if len(sys.argv) > 2 else "gbm"
TAG = "" if TAG in ("current", "''") else TAG
MS = 16
GROUPS = {"d_fft": ["d_fft"],
          "freq_diffs (d_fft, d_mains, d_half)": ["d_fft", "d_mains", "d_half"],
          "mains_residual (8 features)": [n for n in FE.NAMES if n.startswith("mains_")]}


def make():
    if MODEL == "rf":
        return RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=2, random_state=0)
    return HistGradientBoostingRegressor(learning_rate=0.05, max_depth=6, max_iter=400,
                                         loss="absolute_error", random_state=0)


def cv_score(pred, y, rec):
    return pd.Series(np.abs(pred - y)).groupby(rec).median().mean()


real = np.load(f"/home/claude/mmr-ml/processed/ds{TAG}_exp1.npz")
lev = real["record"] // 10
sel16 = real["win_ms"] == MS
rng = np.random.default_rng(0)
cols = list(FE.NAMES)

full, perm, abl = [], {c: [] for c in cols}, {g: [] for g in GROUPS}
comp = []
for k in range(5):
    tr = np.load(f"/home/claude/mmr-ml/processed/ds{TAG}_sim_fold{k}_realistic.npz")
    v = (lev == k) & sel16
    Xv, fv, yv, rv = real["F"][v], real["f_nlls"][v], real["y"][v], real["record"][v]
    m = make().fit(tr["F"], tr["y"] - tr["f_nlls"])
    base = cv_score(fv + m.predict(Xv), yv, rv)
    full.append(base); comp.append(cv_score(fv, yv, rv))
    for i, c in enumerate(cols):
        inc = []
        for _ in range(5):
            Xp = Xv.copy(); Xp[:, i] = rng.permutation(Xp[:, i])
            inc.append(cv_score(fv + m.predict(Xp), yv, rv) - base)
        perm[c].append(np.mean(inc))
    for g, names in GROUPS.items():
        keep = [i for i, c in enumerate(cols) if c not in names]
        mg = make().fit(tr["F"][:, keep], tr["y"] - tr["f_nlls"])
        abl[g].append(cv_score(fv + mg.predict(Xv[:, keep]), yv, rv))
    print(f"fold {k} done", flush=True)

print(f"\n== dataset '{TAG or 'current'}', model {MODEL}, {MS} ms ==")
print(f"comparator CV error      : {np.mean(comp):.4f} Hz")
print(f"full model CV error      : {np.mean(full):.4f} Hz  (gain {np.mean(comp)-np.mean(full):.4f})")
for g in GROUPS:
    e = np.mean(abl[g])
    print(f"without {g:38s}: {e:.4f} Hz  (gain left {np.mean(comp)-e:.4f}, "
          f"{100*(np.mean(comp)-e)/(np.mean(comp)-np.mean(full)):.0f} % of full gain)")
pi = pd.Series({c: np.mean(perm[c]) for c in cols}).sort_values(ascending=False)
print("\npermutation importance (increase of CV error, Hz), top 8:")
print(pi.head(8).round(4).to_string())
out = pd.DataFrame({"perm_increase_Hz": pi})
out.to_csv("/home/claude/audit2/importance_rerun.csv")
