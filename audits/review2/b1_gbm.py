import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
P='/home/claude/mmr-ml/processed/'
real=np.load(P+'ds_exp1.npz'); lev=real['record']//10
def mk(): return HistGradientBoostingRegressor(learning_rate=0.05,max_depth=6,max_iter=400,loss='absolute_error',random_state=0)
out={}
for noise in ['realistic','white']:
    pred=np.zeros(len(real['y']))
    for k in range(5):
        tr=np.load(P+f'ds_sim_fold{k}_{noise}.npz')
        m=mk().fit(tr['F'],tr['y']-tr['f_nlls'])
        print(noise,k,'n_train',len(tr['y']),'early_stopping',m.do_early_stopping_ if hasattr(m,'do_early_stopping_') else None,'n_iter',m.n_iter_)
        v=lev==k; pred[v]=real['f_nlls'][v]+m.predict(real['F'][v])
    out[noise]=pred
    # determinism check: refit fold0 again
m1=mk().fit(tr['F'],tr['y']-tr['f_nlls']); m2=mk().fit(tr['F'],tr['y']-tr['f_nlls'])
print('determinism max diff',np.abs(m1.predict(real['F'])-m2.predict(real['F'])).max())
np.savez('cv_preds.npz',real=out['realistic'],white=out['white'],y=real['y'],f_nlls=real['f_nlls'],rec=real['record'],win=real['win_ms'],f_fft=real['f_fft'])
s=lambda e,w: pd.Series(np.abs(e[real['win_ms']==w])).groupby(real['record'][real['win_ms']==w]).median()
for w in (16,50):
  print(w,'comp',s(real['f_nlls']-real['y'],w).groupby(lambda r:r//10).mean().mean(),'ml',s(out['realistic']-real['y'],w).groupby(lambda r:r//10).mean().mean(),'white',s(out['white']-real['y'],w).groupby(lambda r:r//10).mean().mean())
print('fallback on exp1:',real['F'][:,3].sum())
