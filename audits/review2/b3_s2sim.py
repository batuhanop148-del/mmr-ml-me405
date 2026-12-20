"""Simulated Exp2-like 0.3 s records (NO Exp2 data used): how large is the
constrained-vs-free label shift s2 for a given f_nat offset, and does the free
fit recover the truth (with optional 800 Hz interference)?"""
import sys, time; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd
import fit_mmr as F, mmr_model as m
from concurrent.futures import ProcessPoolExecutor
fs=61035.15625; N=18312
_Z=np.load('/home/claude/mmr-ml/processed/exp1_residuals.npz'); Z={'r25':_Z['r25']}
fits=pd.read_csv('/home/claude/mmr-ml/processed/exp1_fits.csv')
r0=fits.iloc[25]; SV=np.array([r0.Sv0,r0.Sv1,r0.Sv2]); SU=np.array([r0.Su0,r0.Su1,r0.Su2])
def make(phi_deg,fnat,D,gain,seed,r800=0.0,rid=25):
    rng=np.random.default_rng(seed)
    psi=rng.uniform(0,2*np.pi)
    t=np.arange(N)/fs
    P,V=m.simulate_trajectory(np.deg2rad(phi_deg),D,fnat,psi,t)
    S=m.signal_from_state(P,V,SV*gain,SU*gain)
    res=Z[f'r{rid}']; noise=np.concatenate([res,res],1)[:,:N]
    x=S+noise
    if r800:
        a0=np.abs(S[0]).max()
        x[0]+=r800*a0*np.cos(2*np.pi*800*t+rng.uniform(0,2*np.pi))
    return x,P,V
def labels(fit,n,cent):
    P,V=F.fitted_trajectory(fit,fs,n); return m.instantaneous_frequency(P,V,fit['f_nat'])[cent]
def job(a):
    phi,dfn,gain,r800,seed=a
    fnat=810.0; D=5.6
    x,P,V=make(phi,fnat,D,gain,seed,r800)
    t0=time.time()
    fr=F.fit_record(x,fs)
    n=fr['n_fit']; w=int(round(0.016*fs)); h=int(round(0.01*fs))
    cent=np.arange(0,n-w+1,h)+w//2
    cut=F.settling_samples(fs)
    true=m.instantaneous_frequency(P[cut:cut+n],V[cut:cut+n],fnat)[cent]
    lf=labels(fr,n,cent)
    out=dict(phi=phi,dfn=dfn,gain=gain,r800=r800,seed=seed,n_fit=n,succ=fr['success'],nfev=fr['nfev'],
             fnat_free=fr['f_nat'],phi_fit=np.rad2deg(fr['phi_max']),free_err_med=np.median(lf-true),free_err_absmax=np.abs(lf-true).max(),
             t_free=time.time()-t0)
    if dfn is not None:
        con=F.fit_record(x,fs,fix_D=D,fix_f_nat=fnat+dfn)
        out['shift_med']=np.median(labels(con,n,cent)-lf); out['shift_absmax']=np.abs(labels(con,n,cent)-lf).max()
    return out
if __name__=='__main__':
    jobs=[]
    for phi in (10,20,29):
        for dfn in (0.16,0.5,1.0,1.5):
            jobs.append((phi,dfn,4.5,0.0,1))
    for phi in (10,29):
        for r in (0.01,0.03,0.1):
            jobs.append((phi,None,4.5,r,2))
    with ProcessPoolExecutor(2) as ex: rows=list(ex.map(job,jobs))
    df=pd.DataFrame(rows); pd.set_option('display.width',250); print(df.round(4).to_string()); df.to_csv('s2_sim.csv',index=False)
