# Check 7: does the residual near 810 Hz (model mismatch) scale with signal level? (absolute noise model assumption)
import sys; sys.path.insert(0,'/home/claude/mmr-ml/scripts')
import numpy as np, pandas as pd
from scipy.signal import welch
from noise_model import decompose, K
Z=np.load('/home/claude/mmr-ml/processed/exp1_residuals.npz'); fs=float(Z['fs'])
fits=pd.read_csv('/home/claude/mmr-ml/processed/exp1_fits.csv')
rows=[]
for r in range(0,50,2):
    f0,amp,bb=decompose(Z[f'r{r}'],fs)
    f,P=welch(bb[0],fs,nperseg=8192)
    near=np.median(P[(f>795)&(f<825)]); far=np.median(P[(f>1000)&(f<1500)])
    a800=np.abs(amp[list(K).index(16),0]); a750=np.abs(amp[list(K).index(15),0]); a850=np.abs(amp[list(K).index(17),0])
    rows.append(dict(rec=r,lev=r//10,near810=near,far=far,ratio=near/far,a800=a800,a750=a750,a850=a850,
                     a800_ch1=np.abs(amp[list(K).index(16),1]),a850_ch1=np.abs(amp[list(K).index(17),1]),a750_ch1=np.abs(amp[list(K).index(15),1])))
df=pd.DataFrame(rows); pd.set_option('display.width',250)
print(df.groupby('lev').mean().drop(columns='rec').to_string(float_format=lambda v:f'{v:.3g}'))
