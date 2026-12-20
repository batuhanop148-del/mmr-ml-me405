# Check 2: noise-free simulated windows: bias of damped NLLS / FFT vs label, as function of amplitude
import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd
import mmr_model as m, baselines as B
from mmr_sim import Simulator, RANGES, PAD
fs=125e6/2048
fits=pd.read_csv('/home/claude/mmr-ml/processed/exp1_fits.csv')
SENS=np.stack([[[r.Sv0,r.Sv1,r.Sv2],[r.Su0,r.Su1,r.Su2]] for r in fits.itertuples()])
class Zero:
    def sample(self,B,n,rng,kind=None): return 0.0
sim=Simulator(fs,Zero(),SENS)
rng=np.random.default_rng(5)
for ms in (16,50):
    n=int(round(ms*1e-3*fs))
    for amp in (5,10,20,30,45,70):
        B_=40
        p=sim.sample_params(B_,rng); p['phi_amp']=np.full(B_,np.deg2rad(amp)); p['D']=np.full(B_,5.6); p['f_nat']=np.full(B_,812.0)
        X,lab,_=sim.simulate(B_,n,rng,params=p)
        e=np.array([B.nlls_damped(x,fs) for x in X])-lab['f_inst']
        # alternative label: index (n-1)/2 vs n//2 -> negligible; also label at window start/end to see chirp
        print(f"{ms} ms amp {amp:2d} deg: noise-free NLLS-label bias mean {e.mean():+.4f} median|e| {np.median(abs(e)):.4f} max|e| {abs(e).max():.4f} Hz")
