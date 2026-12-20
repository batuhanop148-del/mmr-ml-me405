import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, stats_tests as S
from scipy.stats import wilcoxon
rng=np.random.default_rng(1)
# 1) bisection lower bound vs exact Walsh-average order statistic
from itertools import product
def exact_lb(d,alpha=0.05):
    n=len(d); i,j=np.triu_indices(n); W=np.sort((d[i]+d[j])/2)
    # find k: largest shift m with p<alpha  -> lower bound is W[k]
    for k in range(len(W)):
        m=W[k]-1e-12
        if wilcoxon(d-m,alternative='greater').pvalue>=alpha: return W[k-1] if k>0 else -np.inf, k
    return None
bad=0
for t in range(200):
    d=rng.normal(0.01,0.02,25)
    r=S.test(d,0.0)
    lb,k=exact_lb(d)
    # equivalence check at random deltas
    for delta in rng.uniform(d.min(),d.max(),20):
        rr=S.test(d,delta)
        if rr['reject']!=(rr['lower95']>delta): bad+=1
    if t<3: print('bisection lb',r['lower95'],' walsh-order lb',lb,' k(1-based)',k)
print('reject != (lower95>delta) mismatches:',bad)
# 2) method used by scipy for n=25 without zeros
d=rng.normal(0,1,25)
print('auto exact?', wilcoxon(d,alternative='greater').pvalue, wilcoxon(d,alternative='greater',method='exact').pvalue, wilcoxon(d,alternative='greater',method='approx').pvalue)
# zeros: if some d-delta==0 (e.g. delta exactly equal), method switches
d2=d.copy(); d2[:2]=0
print('with zeros auto',wilcoxon(d2,alternative='greater').pvalue,'exact',wilcoxon(d2,alternative='greater',method='exact').pvalue)
# 3) monotonicity of p in shift (needed for bisection)
d=rng.normal(0.01,0.02,25); ms=np.linspace(d.min()-0.01,d.max(),4000); p=[wilcoxon(d-m,alternative='greater').pvalue for m in ms]
print('p monotone non-decreasing in shift:',np.all(np.diff(p)>=-1e-12))
# 4) type-I error of the delta test at the boundary: true level differences symmetric around delta
for sd in (0.005,0.02):
    rej=np.mean([wilcoxon(rng.normal(0.02,sd,25)-0.02,alternative='greater').pvalue<0.05 for _ in range(4000)])
    print('size at d=delta, sd',sd,rej)
# skewed differences: median==delta but mean>delta -> Wilcoxon tests pseudo-median, not median
rej=np.mean([wilcoxon((rng.exponential(0.01,25)-0.01*np.log(2))+0.02-0.02,alternative='greater').pvalue<0.05 for _ in range(4000)])
print('rejection rate when MEDIAN = delta but distribution right-skewed (exponential):',rej)
