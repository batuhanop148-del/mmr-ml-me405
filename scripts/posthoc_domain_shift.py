"""POST-HOC (exploratory): covariate shift between the simulated training windows and the real
windows. (a) Fraction of real windows whose features lie outside the range of the final realistic
training set (per feature and any feature), (b) a domain classifier (gradient boosting, 5-fold CV
ROC AUC) separating simulated from real windows, for Exp1 and Exp2.
Usage: python scripts/posthoc_domain_shift.py results_exp2"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, features as FE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
D = sys.argv[1] if len(sys.argv) > 1 else "results_exp2"
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "processed")
tr = np.load(f"{P}/ds_sim_foldfinal_realistic.npz"); Ft = tr["F"]
lo, hi = Ft.min(0), Ft.max(0); p01, p99 = np.percentile(Ft, [0.5, 99.5], axis=0)
e1 = np.load(f"{P}/ds_exp1.npz")["F"]
W = pd.read_csv(f"{D}/windows.csv.gz"); e2 = W[[f"F{i}" for i in range(len(FE.NAMES))]].values
rows = []
for name, F in (("Exp1", e1), ("Exp2", e2)):
    out = (F < lo) | (F > hi); tail = (F < p01) | (F > p99)
    per = pd.Series(out.mean(0), index=FE.NAMES)
    print(f"{name}: windows with ANY feature outside the training range: {out.any(1).mean():.1%}; "
          f"outside the central 99 %: {tail.any(1).mean():.1%}")
    print("   features outside the range (fraction of windows):", per[per > 0].round(3).to_dict())
    rng = np.random.default_rng(0); idx = rng.choice(len(Ft), len(F), replace=len(F) > len(Ft))
    X = np.vstack([Ft[idx], F]); y = np.r_[np.zeros(len(F)), np.ones(len(F))]
    auc = cross_val_score(HistGradientBoostingClassifier(random_state=0), X, y, cv=5, scoring="roc_auc").mean()
    print(f"   domain classifier sim vs {name}: ROC AUC {auc:.3f}")
    rows.append(dict(data=name, any_out_of_range=out.any(1).mean(), any_outside_99=tail.any(1).mean(), auc=auc,
                     **{f"out_{k}": v for k, v in per.items()}))
pd.DataFrame(rows).to_csv(f"{D}/posthoc_domain_shift.csv", index=False)
