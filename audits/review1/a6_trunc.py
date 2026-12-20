# Check 6: label pipeline on Exp2-length records: truncate Exp1 records to 0.3 s (18312 samples), refit, compare labels
import sys, time; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import h5py, numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import fit_mmr as F, mmr_model as m
from real_windows import fit_from_row
with h5py.File('/mnt/user-data/uploads/Exp1_MMRS.h5') as f:
    D=f['data'][()]; fs=f['sequence/baseFrequency'][()]/f['sequence/decimation'][()]
fits=pd.read_csv('/home/claude/mmr-ml/processed/exp1_fits.csv')
N2=18312
def one(r):
    t0=time.time()
    res=F.fit_record(D[r,:,:N2].astype(float),fs)
    n=res['n_fit']; full=fit_from_row(fits.iloc[r])
    P,V=F.fitted_trajectory(res,fs,n); fl_t=m.instantaneous_frequency(P,V,res['f_nat'])
    P2,V2=F.fitted_trajectory(full,fs,n); fl_f=m.instantaneous_frequency(P2,V2,full['f_nat'])
    w=int(0.016*fs); c=np.arange(w//2,n-w//2,int(0.01*fs))
    d=fl_t[c]-fl_f[c]
    y,_=F.preprocess(D[r,:,:N2].astype(float),fs); y=y[:,:n]
    s=m.signal_from_state(P,V,res['Sv'],res['Su']); rel=np.std(y[0]-s[0])/np.std(y[0])
    return dict(rec=r,n_fit_trunc=n,n_fit_full=int(fits.n_fit[r]),f_nat_t=res['f_nat'],f_nat_full=full['f_nat'],D_t=res['D'],D_full=fits.D[r],
                label_diff_median=np.median(d),label_diff_absmax=np.abs(d).max(),rel_resid_ch0=rel,success=res['success'],sec=time.time()-t0)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as ex: rows=list(ex.map(one,[0,5,12,18,23,29,31,36,44,48]))
    df=pd.DataFrame(rows); pd.set_option('display.width',250); print(df.round(4).to_string()); df.to_csv('trunc_labels.csv',index=False)
