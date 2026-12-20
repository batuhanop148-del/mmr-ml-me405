"""POST-HOC (exploratory, not pre-registered): label-robustness check restricted to the
Exp2 levels where the constrained label fit is valid (channel-0 relative residual <= 10 %).
Usage: python scripts/posthoc_label_check.py results_exp2"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, stats_tests as S
D = sys.argv[1] if len(sys.argv) > 1 else "results_exp2"
co = pd.read_csv(f"{D}/label_fits_constrained.csv")
valid = sorted(set(co.record // 10) - set(co[co.rel_resid_ch0 > 0.10].record // 10))
rows = []
for tag in ("free", "constrained"):
    PR = pd.read_csv(f"{D}/per_recording_{tag}.csv")
    g = PR[PR.win_ms == 16].assign(level=lambda x: x.record // 10)
    g = g[g.level.isin(valid)]
    for hyp, A, B in [("H1", "cmp", "ml_real"), ("H2", "ml_white", "ml_real")]:
        d = g.assign(d=g[A] - g[B]).groupby("level").d.mean().values
        rows.append(dict(labels=tag, hyp=hyp, n_levels=len(d), positive=int((d > 0).sum()), **S.three_outcome(d, 0.02)))
out = pd.DataFrame(rows); out.to_csv(f"{D}/posthoc_label_check.csv", index=False)
print(out[["labels", "hyp", "n_levels", "positive", "outcome", "hl", "lower", "upper", "p_direction"]].round(4).to_string(index=False))
