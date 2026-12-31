import warnings, math, json
from pathlib import Path
from itertools import product
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')
BASE=Path('/mnt/data/nhanes_phase123_final'); OUT=Path('/mnt/data/nhanes_phase4_v2')
NODES=['D1_anhedonia','D2_depressed_mood','D3_fatigue','D4_appetite','D5_worthlessness','D6_concentration','D7_psychomotor','D8_death_self_harm','S1_sleep_disturbance','S2_short_sleep','S3_frequent_snoring','S4_sdb_symptom','S5_daytime_sleepiness']; P=len(NODES); TOL=1e-8; SEED=20260820
DOM={n:'depression' if n.startswith('D') else 'sleep' for n in NODES}; ST=np.array(list(product([0.,1.],repeat=P)),float); DEP=np.array([i for i,n in enumerate(NODES) if DOM[n]=='depression']); SLP=np.array([i for i,n in enumerate(NODES) if DOM[n]=='sleep'])
def fit_w(df,C):
    Xall=df[NODES].to_numpy(float); w=df.WTMEC2YR.to_numpy(float); w=w/w.mean(); D=np.zeros((P,P)); h=np.zeros(P)
    for i in range(P):
        idx=[j for j in range(P) if j!=i]; y=Xall[:,i].astype(int); X=Xall[:,idx]
        if np.unique(y).size<2:
            p0=np.average(y,weights=w); p0=np.clip(p0,1e-8,1-1e-8); co=np.zeros(P-1); inter=math.log(p0/(1-p0))
        else:
            m=LogisticRegression(penalty='l1',solver='liblinear',C=float(C[i]),fit_intercept=True,max_iter=5000,tol=1e-8,random_state=SEED); m.fit(X,y,sample_weight=w); co=m.coef_[0]; inter=m.intercept_[0]
        D[i,idx]=co; h[i]=inter
    J=np.zeros((P,P))
    for i in range(P):
        for j in range(i+1,P):
            a,b=D[i,j],D[j,i]
            if abs(a)>TOL and abs(b)>TOL: J[i,j]=J[j,i]=(a+b)/2
    return J,h

def pert(J,h):
    en=ST@h+0.5*np.sum((ST@J)*ST,axis=1); pr=np.exp(en-logsumexp(en)); marg=pr@ST; bt=marg.sum(); bd=marg[DEP].sum(); bs=marg[SLP].sum(); out=[]
    for j,n in enumerate(NODES):
        mask=ST[:,j]==0; pc=pr[mask]; pc/=pc.sum(); cm=pc@ST[mask]; rtot=bt-cm.sum(); rprop=rtot-marg[j]; rcross=(bd-cm[DEP].sum()) if DOM[n]=='sleep' else (bs-cm[SLP].sum()); out.append((n,DOM[n],rprop,rcross))
    return pd.DataFrame(out,columns=['node','domain','R_prop_weighted','R_cross_weighted'])
res=[]
for cyc,af,nf,uf in [('2015-2016','analysis_ready_2015_2016.csv','node_metrics_derivation.csv','revised_perturbation_derivation.csv'),('2017-2018','analysis_ready_2017_2018.csv','node_metrics_validation.csv','revised_perturbation_validation.csv')]:
    df=pd.read_csv(BASE/af); C=pd.read_csv(BASE/nf).selected_C.to_numpy(float); J,h=fit_w(df,C); p=pert(J,h); p.insert(0,'cycle',cyc); u=pd.read_csv(OUT/uf)[['node','R_prop','R_cross']]; m=p.merge(u,on='node'); m['delta_R_prop_weighted_minus_unweighted']=m.R_prop_weighted-m.R_prop; m['delta_R_cross_weighted_minus_unweighted']=m.R_cross_weighted-m.R_cross; m.to_csv(OUT/f'weighted_sensitivity_{cyc.replace("-","_")}.csv',index=False); res.append(m)
d,v=res
sp=lambda a,b:float(spearmanr(a,b).statistic)
summary={'status':'COMPLETE','weighting':'WTMEC2YR normalized to mean 1; same frozen nodewise C; sensitivity only, not a design-based variance analysis','derivation_weighted_vs_unweighted_R_prop_spearman':sp(d.R_prop_weighted,d.R_prop),'validation_weighted_vs_unweighted_R_prop_spearman':sp(v.R_prop_weighted,v.R_prop),'weighted_temporal_R_prop_spearman':sp(d.R_prop_weighted,v.R_prop_weighted),'derivation_weighted_vs_unweighted_R_cross_spearman':sp(d.R_cross_weighted,d.R_cross),'validation_weighted_vs_unweighted_R_cross_spearman':sp(v.R_cross_weighted,v.R_cross),'weighted_temporal_R_cross_spearman':sp(d.R_cross_weighted,v.R_cross_weighted),'max_abs_R_prop_weighting_difference_derivation':float(np.max(np.abs(d.delta_R_prop_weighted_minus_unweighted))),'max_abs_R_prop_weighting_difference_validation':float(np.max(np.abs(v.delta_R_prop_weighted_minus_unweighted)))}
(OUT/'weighted_sensitivity_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8'); print(json.dumps(summary,indent=2))
