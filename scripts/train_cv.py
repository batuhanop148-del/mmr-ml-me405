"""
train_cv.py -- Step 3: leave-one-level-out cross-validation of the correction models.

For every fold k (held-out Exp1 excitation level k):
  train : simulated windows of fold k (noise model from the other four levels)
  valid : real Exp1 windows of level k (never used for that fold's noise model)
Target: delta_f = f_label - f_nlls; prediction f_ML = f_nlls + delta_f_hat.
Score : for each held-out recording, the median |error| over its windows of a
        given length; averaged over the recordings and then over the folds
        ("CV error"). The 16 ms score selects the model (H1 is tested at 16 ms).
Models: ridge, LASSO (feature selection), gradient boosting, random forest, MLP,
        each with a small hyperparameter grid; all inside a scaling pipeline.
Usage: python scripts/train_cv.py [noise]      noise = realistic (default) | white
"""
import sys, itertools, numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import features as FE

NOISE = sys.argv[1] if len(sys.argv) > 1 else "realistic"
LENGTHS = (16, 20, 25, 33, 50)


def model_grid():
    for a in (1e-3, 1e-2, 1e-1, 1, 10):
        yield "ridge", dict(alpha=a), lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a))
    for a in (1e-4, 1e-3, 1e-2):
        yield "lasso", dict(alpha=a), lambda a=a: make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=20000))
    for lr, d, loss in itertools.product((0.05, 0.1), (3, 6), ("squared_error", "absolute_error")):
        yield "gbm", dict(lr=lr, depth=d, loss=loss), lambda lr=lr, d=d, loss=loss: HistGradientBoostingRegressor(
            learning_rate=lr, max_depth=d, max_iter=400, loss=loss, random_state=0)
    for leaf in (5, 20):
        yield "rf", dict(min_leaf=leaf), lambda leaf=leaf: RandomForestRegressor(
            n_estimators=200, min_samples_leaf=leaf, n_jobs=2, random_state=0)
    for a in (1e-4, 1e-2):
        yield "mlp", dict(alpha=a), lambda a=a: make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(64, 64), alpha=a, early_stopping=True, max_iter=500, random_state=0))


def per_recording_median(err, rec):
    s = pd.Series(np.abs(err)).groupby(rec).median()
    return s.values


def per_rec_rows(model, params, err, rec, win):
    out = []
    for ms in LENGTHS:
        m = win == ms
        for r, v in pd.Series(np.abs(err[m])).groupby(rec[m]).median().items():
            out.append(dict(model=model, params=params, win_ms=ms, record=int(r), med_abs_err=v))
    return out


def score(err, rec, win):
    return {ms: per_recording_median(err[win == ms], rec[win == ms]).mean() for ms in LENGTHS}


if __name__ == "__main__":
    real = np.load("../processed/ds_exp1.npz")
    level = real["record"] // 10
    rows, rec_rows = [], []
    # baselines on the same validation windows
    for k in range(5):
        v = level == k
        for name, f in [("nlls (H1 comparator)", real["f_nlls"]), ("fft", real["f_fft"]), ("nlls+mains", real["f_mains"])]:
            sc = score(f[v] - real["y"][v], real["record"][v], real["win_ms"][v])
            rec_rows += per_rec_rows(name, "", f[v] - real["y"][v], real["record"][v], real["win_ms"][v])
            rows.append(dict(model=name, params="", fold=k, **{f"{ms}ms": sc[ms] for ms in LENGTHS}))
    for name, params, make in model_grid():
        for k in range(5):
            tr = np.load(f"../processed/ds_sim_fold{k}_{NOISE}.npz")
            m = make().fit(tr["F"], tr["y"] - tr["f_nlls"])
            v = level == k
            pred = real["f_nlls"][v] + m.predict(real["F"][v])
            sc = score(pred - real["y"][v], real["record"][v], real["win_ms"][v])
            rec_rows += per_rec_rows(name, str(params), pred - real["y"][v], real["record"][v], real["win_ms"][v])
            rows.append(dict(model=name, params=str(params), fold=k, **{f"{ms}ms": sc[ms] for ms in LENGTHS}))
        print(name, params, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"../processed/cv_{NOISE}.csv", index=False)
    pd.DataFrame(rec_rows).to_csv(f"../processed/cv_{NOISE}_per_recording.csv", index=False)
    cv = df.groupby(["model", "params"])[[f"{ms}ms" for ms in LENGTHS]].mean().sort_values("16ms")
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
    print(cv.round(4).to_string())
