# Recall by lesion-size group (paper Table 3), two-level bootstrap; first line per dataset checks tab:strict_detection.
import sys; sys.path.insert(0,'analysis')
import pandas as pd,numpy as np
from stats_significance import SEED,boot_weights,patient_of
L=pd.read_csv('results/lesion_tables/lesions.csv'); M=['CATMIL','DiceCE','Tversky','FocalTversky','CCDiceCE']
def go(d,l,cs,name):
    pt=[patient_of(c) for c in cs]
    t=lambda m,f:l[l.model==m].groupby(['fold','case']).detected.agg(f).unstack().reindex(index=range(5),columns=cs).fillna(0).to_numpy(float)
    n=t('CATMIL','count'); S={m:t(m,'sum') for m in M}; o=[]
    for r in ('DiceCE','CCDiceCE'):
        ws,wf=boot_weights(pt,np.random.default_rng(SEED)); f=lambda A:np.einsum('bf,fc,bc->b',wf,A,ws)
        with np.errstate(all='ignore'): q=(f(S['CATMIL'])-f(S[r]))/f(n)
        a,b=np.nanpercentile(q,[2.5,97.5]); o.append(f"{r} {(S['CATMIL'].sum()-S[r].sum())/n.sum():+.5f} [{a:+.6f},{b:+.6f}] nan{np.isnan(q).sum()}")
    print(d,name,int(n[0].sum()),[f"{S[m].sum()/n.sum():.4f}" for m in M],[int(S[m].sum()) for m in M],*o)
for d in('MSLesSeg','3D-MR-MS'):
    D=L[L.dataset==d]; cs=sorted(D.case.unique(),key=lambda c:(patient_of(c),c))
    go(d,D[D.size_vox<=150],cs,'CHECK<=150vox')
    for lo,hi in((0,10),(10,100),(100,1000),(1000,1e9)): go(d,D[(D.size_mm3>lo)&(D.size_mm3<=hi)],cs,(lo,hi))
