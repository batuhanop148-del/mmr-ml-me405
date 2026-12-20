import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, features as FE
P='/home/claude/mmr-ml/processed/'
names=FE.NAMES
for nm in [f'ds_sim_fold{k}_{n}' for k in (0,1,2,3,4,'final') for n in ('realistic',)]+['ds_exp1']:
    d=np.load(P+nm+'.npz'); F=d['F']
    i_fft=names.index('d_fft'); i_half=names.index('d_half'); i_m=names.index('d_mains')
    ff=d['f_fft']; y=d['y']; fn=d['f_nlls']
    t=y-fn
    print(f"{nm:28s} N={len(y)} f_fft at clip edge: {np.sum((ff<650.02)|(ff>849.98))}, |d_half|>50: {np.sum(abs(F[:,i_half])>50)}, |target|>1Hz: {np.mean(abs(t)>1):.3f}, target med|.| {np.median(abs(t)):.4f}, max|t| {abs(t).max():.1f}, d_mains q99 {np.quantile(abs(F[:,i_m]),.99):.3f}, nlls at bound {np.sum((fn<650.01)|(fn>849.99))}, NaN {np.isnan(F).sum()}")
