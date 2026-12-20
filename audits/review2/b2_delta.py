import numpy as np, pandas as pd
Z=np.load('cv_preds.npz'); ls=pd.read_csv('/home/claude/mmr-ml/processed/exp1_label_sensitivity.csv').set_index('record')
y,rec,win=Z['y'],Z['rec'],Z['win']
def levd(a,b,yy,w=16):
    m=win==w
    ea=pd.Series(np.abs(a[m]-yy[m])).groupby(rec[m]).median(); eb=pd.Series(np.abs(b[m]-yy[m])).groupby(rec[m]).median()
    return (ea-eb).groupby(lambda r:r//10).mean().values
def sgn(a,w=16):
    m=win==w; return pd.Series(a[m]-y[m]).groupby(rec[m]//10).median().values
print('signed median err by level (16ms): comp',sgn(Z['f_nlls']).round(4),' ML',sgn(Z['real']).round(4),' white',sgn(Z['white']).round(4))
for name,a,b in [('H1',Z['f_nlls'],Z['real']),('H2',Z['white'],Z['real'])]:
    d0=levd(a,b,y)
    print(name,'d0',d0.round(4))
    for eps in (-0.04,-0.02,0.02,0.04):
        d=levd(a,b,y+eps); print(f'  label+{eps:+.2f}: d',d.round(4),' delta d',(d-d0).round(4))
    sh=ls.label_diff_median.reindex(rec).values
    d=levd(a,b,y+sh); print('  actual constrained-free per-rec median shift: delta d',(d-d0).round(4), 'shift level means',ls.groupby('level').label_diff_median.mean().round(4).values)
