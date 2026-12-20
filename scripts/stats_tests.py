"""
stats_tests.py -- Pre-registered hypothesis test and power analysis (Step 3b).

Test (H1 and H2, fixed before any Exp2 evaluation):
  unit       : excitation level (Exp2: 25 levels x 10 recordings; recording r -> level r // 10)
  statistic  : for each level, d = mean over its recordings of
               [median |error| of method A  -  median |error| of method B]
               (A = the method expected to be worse: comparator for H1, white-noise model for H2)
  hypothesis : H0: d <= delta  vs  H1: d > delta, with delta = max(0.02 Hz, Exp2 label shift)
  test       : one-sided Wilcoxon signed-rank test on (d - delta), alpha = 0.05
  reported   : Hodges-Lehmann estimate of d and its one-sided 95 % lower confidence bound
               (obtained by inverting the same Wilcoxon test, so "lower bound > delta"
               and "p < 0.05" are the same decision)

Power analysis: the paired recording-level differences observed in the Exp1
cross-validation are resampled into synthetic Exp2-like data sets of 25 levels
x 10 recordings. To keep the level-to-level heterogeneity of Exp1, each
synthetic level draws its 10 recordings (with replacement) from one randomly
chosen Exp1 level. The fraction of data sets in which the test rejects H0 is
the power. A power curve is obtained by shifting all differences by a constant.
"""
import numpy as np
from scipy.stats import wilcoxon

ALPHA = 0.05


def level_differences(err_A, err_B, record, per_level=10):
    """Per-recording median errors of two methods -> one difference per level."""
    d_rec = np.asarray(err_A) - np.asarray(err_B)
    lev = np.asarray(record) // per_level
    return np.array([d_rec[lev == k].mean() for k in np.unique(lev)])


def walsh_hl(d):
    """Hodges-Lehmann estimate: median of all pairwise means (Walsh averages)."""
    d = np.asarray(d)
    i, j = np.triu_indices(len(d))
    return np.median((d[i] + d[j]) / 2)


def test(d, delta, alpha=ALPHA):
    """One-sided Wilcoxon test of H0: d <= delta. Returns dict with p, HL and lower bound."""
    d = np.asarray(d, float)
    p = wilcoxon(d - delta, alternative="greater").pvalue
    # lower confidence bound: largest shift that would still be rejected (bisection)
    lo, hi = d.min() - 1.0, d.max()
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if wilcoxon(d - mid, alternative="greater").pvalue < alpha:
            lo = mid
        else:
            hi = mid
    return dict(p=p, hl=walsh_hl(d), lower95=lo, reject=p < alpha, n=len(d))


def bounds(d, alpha=ALPHA):
    """One-sided (1 - alpha) lower and upper bounds of the Hodges-Lehmann
    pseudo-median of d (together a two-sided 1 - 2*alpha interval), by
    inverting the Wilcoxon signed-rank test (bisection)."""
    d = np.asarray(d, float)
    span = d.max() - d.min() + 1.0

    def search(alt):
        lo, hi = d.min() - span, d.max() + span
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            rej = wilcoxon(d - mid, alternative=alt).pvalue < alpha
            if alt == "greater":          # rejected while mid is below the bound
                lo, hi = (mid, hi) if rej else (lo, mid)
            else:                         # "less": rejected while mid is above the bound
                lo, hi = (lo, mid) if rej else (mid, hi)
        return 0.5 * (lo + hi)
    return search("greater"), search("less")


def three_outcome(d, delta, alpha=ALPHA):
    """Pre-registered decision (version 2):
      'supported'                 : lower bound L > delta   (difference exceeds delta)
      'smaller than delta shown'  : upper bound U < delta   (difference is below delta)
      'inconclusive'              : otherwise
    L and U are one-sided (1 - alpha) bounds of the Hodges-Lehmann pseudo-median,
    i.e. the decision is a pair of one-sided Wilcoxon tests at level alpha each.
    Also returns the direction test at delta = 0 (secondary)."""
    L, U = bounds(d, alpha)
    out = "supported" if L > delta else ("smaller than delta shown" if U < delta else "inconclusive")
    p_dir = wilcoxon(np.asarray(d, float), alternative="greater").pvalue
    return dict(outcome=out, hl=walsh_hl(d), lower=L, upper=U, delta=delta,
                p_vs_delta=wilcoxon(np.asarray(d, float) - delta, alternative="greater").pvalue,
                p_equivalence=wilcoxon(np.asarray(d, float) - delta, alternative="less").pvalue,
                p_direction=p_dir, n=len(d))


def holm(pvals):
    """Holm step-down adjusted p-values."""
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj


def power(d_rec, rec_level, delta, shift=0.0, n_levels=25, per_level=10, n_sim=2000, seed=0):
    """Monte-Carlo power of `test` for Exp2-like data built from Exp1 recording differences."""
    rng = np.random.default_rng(seed)
    d_rec = np.asarray(d_rec) + shift
    groups = [d_rec[rec_level == k] for k in np.unique(rec_level)]
    hits = 0
    for _ in range(n_sim):
        d = np.array([rng.choice(groups[rng.integers(len(groups))], per_level).mean()
                      for _ in range(n_levels)])
        hits += wilcoxon(d - delta, alternative="greater").pvalue < ALPHA
    return hits / n_sim
