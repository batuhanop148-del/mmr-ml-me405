"""POST-HOC (exploratory): how much does the H2 result at 16 ms depend on which white-noise model
is used? Every white-noise configuration of the CV grid that is a tree model, plus the v1 choice,
is trained on the final white set and evaluated on the stored Exp2 windows (free labels).
Usage: python scripts/posthoc_white_model_choice.py results_exp2"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, stats_tests as S, features as FE
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
D = sys.argv[1] if len(sys.argv) > 1 else "results_exp2"
P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "processed")
W = pd.read_csv(f"{D}/windows.csv.gz"); W = W[W.win_ms == 16]
F = W[[f"F{i}" for i in range(len(FE.NAMES))]].values
tw = np.load(f"{P}/ds_sim_foldfinal_white.npz")
cv = pd.read_csv(f"{P}/cv_white.csv").groupby(["model", "params"])["16ms"].mean()
configs = [("rf", 5), ("rf", 20)] + [("gbm", (lr, d, loss)) for lr in (0.05, 0.1) for d in (3, 6) for loss in ("squared_error", "absolute_error")]
rows = []
for kind, par in configs:
    if kind == "rf":
        m = RandomForestRegressor(n_estimators=200, min_samples_leaf=par, n_jobs=2, random_state=0); key = ("rf", f"{{'min_leaf': {par}}}")
    else:
        lr, d, loss = par
        m = HistGradientBoostingRegressor(learning_rate=lr, max_depth=d, max_iter=400, loss=loss, random_state=0)
        key = ("gbm", f"{{'lr': {lr}, 'depth': {d}, 'loss': '{loss}'}}")
    m.fit(tw["F"], tw["y"] - tw["f_nlls"])
    e_white = (W.f_cmp + m.predict(F) - W.y_free).abs()
    e_real = (W.f_ml_real - W.y_free).abs()
    PR = pd.DataFrame({"record": W.record, "w": e_white, "r": e_real}).groupby("record").median()
    d_lev = (PR.w - PR.r).groupby(PR.index // 10).mean().values
    r = S.three_outcome(d_lev, 0.02)
    rows.append(dict(white_model=f"{key[0]} {key[1]}", cv_16ms=cv.get(key, np.nan), hl=r["hl"], lower=r["lower"],
                     upper=r["upper"], outcome=r["outcome"], p_direction=r["p_direction"]))
out = pd.DataFrame(rows).sort_values("cv_16ms"); out.to_csv(f"{D}/posthoc_white_model_choice.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 70)
print(out.round(4).to_string(index=False))
