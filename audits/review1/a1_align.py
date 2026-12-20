# Check 1: time alignment between filtered data and fitted trajectory (Exp1 only)
import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import h5py, numpy as np, pandas as pd
import fit_mmr as F, mmr_model as m
from real_windows import cut_windows, fit_from_row
with h5py.File('/mnt/user-data/uploads/Exp1_MMRS.h5') as f:
    D=f['data'][()]; fs=f['sequence/baseFrequency'][()]/f['sequence/decimation'][()]
fits=pd.read_csv('/home/claude/mmr-ml/processed/exp1_fits.csv')
for r in [0,15,27,38,49]:
    row=fits.iloc[r]; fit=fit_from_row(row); n=fit['n_fit']
    y,t=F.preprocess(D[r].astype(float),fs); y=y[:,:n]
    P,V=F.fitted_trajectory(fit,fs,n)
    s=m.signal_from_state(P,V,[row.Sv0,row.Sv1,row.Sv2],[row.Su0,row.Su1,row.Su2])
    # residual energy vs integer lag
    lags=range(-5,6); e=[]
    for L in lags:
        a=y[0,50+L:n-50+L]; b=s[0,50:n-50]; e.append(np.sum((a-b)**2)/np.sum(a**2))
    best=list(lags)[int(np.argmin(e))]
    flab=m.instantaneous_frequency(P,V,fit['f_nat'])
    rate=np.polyfit(np.arange(n)/fs, flab,1)[0]
    print(f"rec {r}: best lag {best} samples, rel resid lag0 {e[5]:.4f} lag+1 {e[6]:.4f}; label chirp rate {rate:.2f} Hz/s -> 1 sample = {rate/fs*1e3:.2e} mHz; label range {flab.min():.3f}-{flab.max():.3f}")
    # local-window cross check: label at centre vs ODE-free local estimate on 100 ms noise-free model window
