"""Rebuild ds_sim_foldfinal_realistic from current locked code and compare arrays."""
import sys, os; sys.path.insert(0,'/home/claude/mmr-ml/scripts'); os.chdir('/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd, time
from noise_model import NoiseModel
from mmr_sim import Simulator
import features as FE
from concurrent.futures import ProcessPoolExecutor
FS=61035.15625
FITS=pd.read_csv('../processed/exp1_fits.csv')
SENS=np.stack([[[r.Sv0,r.Sv1,r.Sv2],[r.Su0,r.Su1,r.Su2]] for r in FITS.itertuples()])
def f1(a):
    x,ms=a; return FE.window_features(x,FS,ms)
if __name__=='__main__':
    t0=time.time()
    nm=NoiseModel(np.load('../processed/exp1_residuals.npz'),list(range(50)),FS)
    rng=np.random.default_rng(105); sim=Simulator(FS,nm,SENS)
    ref=np.load('../processed/ds_sim_foldfinal_realistic.npz')
    Fs=[];ys=[]
    with ProcessPoolExecutor(2) as ex:
      for ms in (16,20,25,33,50):
        X,lab,_=sim.simulate(2400,int(round(ms*1e-3*FS)),rng,noise='realistic')
        out=list(ex.map(f1,[(x,ms) for x in X],chunksize=50))
        Fs.append(np.stack([o[0] for o in out])); ys.append(lab['f_inst'])
    F=np.concatenate(Fs); y=np.concatenate(ys)
    print('y max abs diff',np.abs(y-ref['y']).max(),' F max abs diff',np.nanmax(np.abs(F-ref['F'])),' equal F',np.array_equal(F,ref['F']),' t',time.time()-t0)
