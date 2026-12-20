"""Exp2-like SIMULATED windows (no Exp2 data): parameter ranges from the report's
Table 1 / paper (phi 7.6-28.8 deg, sensitivity gain ~4 x Exp1), realistic Exp1 noise,
optional extra 800 Hz mains tone (relative amplitude r to the ch0 resonance peak).
Final models trained on ds_sim_foldfinal_*. Exact labels."""
import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd, h5py
from sklearn.ensemble import HistGradientBoostingRegressor
from noise_model import NoiseModel
from mmr_sim import Simulator
import features as FE
from concurrent.futures import ProcessPoolExecutor
P='/home/claude/mmr-ml/processed/'
fs=61035.15625
FITS=pd.read_csv(P+'exp1_fits.csv')
SENS=np.stack([[[r.Sv0,r.Sv1,r.Sv2],[r.Su0,r.Su1,r.Su2]] for r in FITS.itertuples()])
_Z=np.load(P+'exp1_residuals.npz'); RES={f'r{i}':_Z[f'r{i}'] for i in range(50)}
nm=NoiseModel(RES,range(50),fs)
def job(args):
    r800,gain,seed,ms=args
    rng=np.random.default_rng(seed)
    rg=dict(phi_amp_deg=(7.6,28.8),f_nat=(805.,815.),D=(4.,8.),gain=(gain*0.9,gain*1.1))
    sim=Simulator(fs,nm,SENS,ranges=rg)
    n=int(round(ms*1e-3*fs)); B=400
    X,lab,S=sim.simulate(B,n,rng)
    if r800:
        t=np.arange(n)/fs
        a0=np.abs(S[:,0]).max(1)
        X[:,0]+= r800*a0[:,None]*np.cos(2*np.pi*800*t[None,:]+rng.uniform(0,2*np.pi,B)[:,None])
    out=[FE.window_features(x,fs,ms) for x in X]
    F=np.stack([o[0] for o in out]); fn=np.array([o[1] for o in out]); ff=np.array([o[3] for o in out])
    return r800,gain,ms,F,fn,ff,lab['f_inst']
if __name__=='__main__':
    mk=lambda: HistGradientBoostingRegressor(learning_rate=0.05,max_depth=6,max_iter=400,loss='absolute_error',random_state=0)
    M={}
    for noise in ('realistic','white'):
        tr=np.load(P+f'ds_sim_foldfinal_{noise}.npz'); M[noise]=mk().fit(tr['F'],tr['y']-tr['f_nlls'])
        print('final',noise,'n_iter_',M[noise].n_iter_)
    TR=np.load(P+'ds_sim_foldfinal_realistic.npz')
    jobs=[(r,g,7,16) for r in (0,0.003,0.01,0.03) for g in (1.0,4.0)]+[(0,4.0,8,50)]
    with ProcessPoolExecutor(2) as ex: res=list(ex.map(job,jobs))
    rows=[]
    lo,hi=np.percentile(TR['F'],0.5,0),np.percentile(TR['F'],99.5,0)
    for r800,g,ms,F,fn,ff,y in res:
        ml=fn+M['realistic'].predict(F); mw=fn+M['white'].predict(F)
        out=((F<lo)|(F>hi)).mean(0)
        rows.append(dict(r800=r800,gain=g,ms=ms,comp=np.median(np.abs(fn-y)),ml=np.median(np.abs(ml-y)),white=np.median(np.abs(mw-y)),fft=np.median(np.abs(ff-y)),
            comp_signed=np.median(fn-y),ml_signed=np.median(ml-y),
            mean_abs_corr=np.mean(np.abs(ml-fn)),frac_any_feat_outside=((F<lo)|(F>hi)).any(1).mean(),
            worst_feat=FE.NAMES[int(np.argmax(out))],worst_frac=out.max(),fallback=F[:,3].mean(),
            log_amp_med=np.median(F[:,-1])))
    df=pd.DataFrame(rows); pd.set_option('display.width',250); print(df.round(4).to_string()); df.to_csv('exp2like_sim.csv',index=False)
