# Check 3: recompute CV per recording for RF (realistic & white) vs NLLS; signed errors; dry-run of planned test on Exp1
import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
import features as FE
P='/home/claude/mmr-ml/processed/'
real=np.load(P+'ds_exp1.npz'); lev=real['record']//10
rows=[]
pred={}
for noise in ('realistic','white'):
    pr=np.full(len(real['y']),np.nan)
    for k in range(5):
        tr=np.load(P+f'ds_sim_fold{k}_{noise}.npz')
        mdl=RandomForestRegressor(n_estimators=200,min_samples_leaf=5,n_jobs=2,random_state=0).fit(tr['F'],tr['y']-tr['f_nlls'])
        v=lev==k; pr[v]=real['f_nlls'][v]+mdl.predict(real['F'][v])
        if noise=='realistic':
            imp=pd.Series(mdl.feature_importances_,index=FE.NAMES).sort_values(ascending=False)
            print('fold',k,'top importances', imp.head(5).round(3).to_dict())
    pred[noise]=pr
df=pd.DataFrame(dict(rec=real['record'],lev=lev,ms=real['win_ms'],y=real['y'],nlls=real['f_nlls'],rf=pred['realistic'],rfw=pred['white'],fft=real['f_fft']))
for c in ('nlls','rf','rfw','fft'): df['e_'+c]=df[c]-df.y
print('\nSigned error (mean, Hz) by level at 16 ms:')
print(df[df.ms==16].groupby('lev')[['e_nlls','e_rf','e_rfw','e_fft']].mean().round(4))
print('Signed error median by length:'); print(df.groupby('ms')[['e_nlls','e_rf']].median().round(4))
g=df.assign(**{f'a_{c}':df['e_'+c].abs() for c in ('nlls','rf','rfw')}).groupby(['ms','rec'])[['a_nlls','a_rf','a_rfw']].median().reset_index()
print('\nwindows per recording at 16 ms:', df[df.ms==16].groupby('rec').size().describe()[['min','max']].to_dict())
for ms in (16,20,25,33,50):
    s=g[g.ms==ms]; d=s.a_nlls-s.a_rf; d2=s.a_rfw-s.a_rf
    p1=wilcoxon(s.a_rf,s.a_nlls,alternative='less').pvalue
    p2=wilcoxon(s.a_rf,s.a_rfw,alternative='less').pvalue
    # level-level (cluster) analysis: 5 levels
    L=s.assign(lev=s.rec//10).groupby('lev')[['a_nlls','a_rf','a_rfw']].mean()
    print(f"{ms} ms: H1-dryrun RF<NLLS p={p1:.2e}, median paired diff {np.median(d):.4f}, mean {d.mean():.4f}, frac recs improved {np.mean(d>0):.2f}, frac improved >0.02 {np.mean(d>0.02):.2f} | H2-dryrun p={p2:.2e} median diff {np.median(d2):.4f} | levels improved H1 {int((L.a_nlls>L.a_rf).sum())}/5, H2 {int((L.a_rfw>L.a_rf).sum())}/5")
df.to_csv('cv_rf_windows.csv',index=False)
