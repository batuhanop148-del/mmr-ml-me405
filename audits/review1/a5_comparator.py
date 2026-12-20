# Check 5: is the H1 comparator's +bias caused by fitting noise-dominated channels 1-2? (Exp1 only)
import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import h5py, numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import wilcoxon
import baselines as B
from real_windows import cut_windows, fit_from_row
with h5py.File('/mnt/user-data/uploads/Exp1_MMRS.h5') as f:
    D=f['data'][()]; fs=f['sequence/baseFrequency'][()]/f['sequence/decimation'][()]
fits=pd.read_csv('/home/claude/mmr-ml/processed/exp1_fits.csv')
Z=np.load('/home/claude/mmr-ml/processed/exp1_residuals.npz')
def nlls_w(X,w,f0):
    n=X.shape[1]; t=(np.arange(n)-n//2)/fs
    Xn=(X*w[:,None]); Xn=Xn/np.abs(Xn).max()
    sol=least_squares(B._damped_resid,[f0,3.0],args=(Xn,t),bounds=([B.BAND[0],-50.0],[B.BAND[1],200.0]))
    return sol.x[0]
rows=[]
for ms in (16,25):
  for r,row in fits.iterrows():
    lev=r//10
    # per-channel noise std from residuals of the OTHER levels (leave-one-level-out)
    cal=[i for i in range(50) if i//10!=lev]
    sd=np.mean([Z[f'r{i}'].std(axis=1) for i in cal],axis=0); w=1/sd
    X,y,_=cut_windows(D[r].astype(float),fit_from_row(row),fs,ms*1e-3,0.01)
    for x,yy in zip(X,y):
        f0=B.fft_peak(x,fs)
        rows.append(dict(ms=ms,rec=r,lev=lev,y=yy,fft=f0,nlls3=B.nlls_damped(x,fs,f0=f0),nlls_ch0=nlls_w(x[:1],np.ones(1),f0),nlls_w=nlls_w(x,w,f0)))
df=pd.DataFrame(rows); df.to_csv('comparator_variants.csv',index=False)
for c in ('fft','nlls3','nlls_ch0','nlls_w'): df['e_'+c]=df[c]-df.y
print('channel noise weights (last fold):',np.round(w/w.max(),3))
for ms in (16,25):
    s=df[df.ms==ms]
    print(f'\n{ms} ms signed median error:',s[[c for c in df if c.startswith('e_')]].median().round(4).to_dict())
    g=s.groupby('rec')[[c for c in df if c.startswith('e_')]].agg(lambda v: np.median(np.abs(v)))
    print(' mean per-recording median |err|:',g.mean().round(4).to_dict())
    print(' by level:'); print(g.groupby(g.index//10).mean().round(4))
cv=pd.read_csv('cv_rf_windows.csv'); s=cv[cv.ms==16]
rf=s.assign(a=s.e_rf.abs()).groupby('rec').a.median()
g=df[df.ms==16].groupby('rec')[['e_nlls_ch0','e_nlls_w']].agg(lambda v: np.median(np.abs(v)))
for c in g:
    print(f'RF vs {c} (16 ms, hop 10 ms): mean per-rec median RF {rf.mean():.4f} vs {g[c].mean():.4f}; one-sided Wilcoxon RF<{c} p={wilcoxon(rf.values,g[c].values,alternative="less").pvalue:.3g}; median diff {np.median(g[c].values-rf.values):.4f}')
