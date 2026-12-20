import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd, features as FE
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
P='/home/claude/mmr-ml/processed/'
real=np.load(P+'ds_exp1.npz'); tr=np.load(P+'ds_sim_foldfinal_realistic.npz')
lo,hi=np.percentile(tr['F'],0.5,0),np.percentile(tr['F'],99.5,0)
o=((real['F']<lo)|(real['F']>hi))
print('Exp1 windows with any feature outside sim 0.5-99.5 pct: %.3f'%o.any(1).mean())
for i in np.argsort(-o.mean(0))[:6]: print('  ',FE.NAMES[i],round(o[:,i].mean(),3), 'real median',np.median(real['F'][:,i]).round(5),'sim pct',lo[i].round(5),hi[i].round(5))
for ms in (16,50):
    a=real['F'][real['win_ms']==ms]; b=tr['F'][tr['win_ms']==ms]
    X=np.vstack([a,b]); y=np.r_[np.ones(len(a)),np.zeros(len(b))]
    p=cross_val_predict(HistGradientBoostingClassifier(random_state=0),X,y,cv=5,method='predict_proba')[:,1]
    # importance-like: fraction of sim windows that the classifier finds Exp1-like
    print(ms,'ms domain AUC %.3f'%roc_auc_score(y,p),' sim windows with p(real)>0.1: %.3f'%(p[y==0]>0.1).mean(),' n_real',len(a))
# target distribution vs correction
print('sim |y-f_nlls| median 16ms', np.median(np.abs(tr['y']-tr['f_nlls'])[tr['win_ms']==16]).round(4),' real',np.median(np.abs(real['y']-real['f_nlls'])[real['win_ms']==16]).round(4))
# phi range: how much of sim mass is near Exp1 log_amp
la=tr['F'][:,-1]; lr=real['F'][:,-1]
print('log_amp real range',lr.min().round(2),lr.max().round(2),' sim frac inside real range',((la>=lr.min())&(la<=lr.max())).mean().round(3),' sim frac within real+1 decade (Exp2-like)',((la>=lr.min()+0.5)&(la<=lr.max()+1)).mean().round(3))
