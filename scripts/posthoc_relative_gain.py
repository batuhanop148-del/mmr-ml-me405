"""POST-HOC (exploratory): Exp2 level trend of the comparator error, the absolute ML gain and the
relative ML gain (gain / comparator error) at 16 ms, free labels.
Usage: python scripts/posthoc_relative_gain.py results_exp2"""
import sys, pandas as pd
from scipy.stats import spearmanr
D = sys.argv[1] if len(sys.argv) > 1 else "results_exp2"
PR = pd.read_csv(f"{D}/per_recording_free.csv"); g = PR[PR.win_ms == 16].assign(level=lambda x: x.record // 10)
lv = g.groupby("level")[["cmp", "ml_real"]].mean()
lv["abs_gain"] = lv.cmp - lv.ml_real; lv["rel_gain"] = lv.abs_gain / lv.cmp
for c in ("cmp", "abs_gain", "rel_gain"):
    r, p = spearmanr(lv.index, lv[c]); print(f"Spearman(level, {c}) = {r:+.2f}, p = {p:.3f}")
print("median relative gain: %.3f" % lv.rel_gain.median())
lv.to_csv(f"{D}/posthoc_relative_gain_by_level.csv")
