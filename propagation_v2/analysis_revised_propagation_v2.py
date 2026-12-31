from __future__ import annotations
import warnings, json, hashlib, math, time
from pathlib import Path
from itertools import product
import numpy as np, pandas as pd
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')
BASE=Path('/mnt/data/nhanes_phase123_final'); OUT=Path('/mnt/data/nhanes_phase4_v2'); OUT.mkdir(exist_ok=True)
NODES=['D1_anhedonia','D2_depressed_mood','D3_fatigue','D4_appetite','D5_worthlessness','D6_concentration','D7_psychomotor','D8_death_self_harm','S1_sleep_disturbance','S2_short_sleep','S3_frequent_snoring','S4_sdb_symptom','S5_daytime_sleepiness']
DOMAINS={n:('depression' if n.startswith('D') else 'sleep') for n in NODES}; P=len(NODES); ZERO_TOL=1e-8; B=500; SEED=20260820
amendment={'project':'Credibility-Aware Virtual Perturbation of Late-Life Depression–Sleep Symptom Systems Using an Ising Model','amendment_date':'2026-08-20','version':'v2.0-propagation-estimand','status':'POST-RESULT METHODOLOGICAL CORRECTION; original Phase 1–3 outputs retained unchanged','trigger':'Original R_total includes the directly clamped node itself, so even a structurally isolated node can show a positive burden reduction. R_total therefore does not identify network propagation.','original_primary_estimand':'R_total(j)=E[sum_k X_k] - E[sum_k X_k | X_j=0]','revised_primary_estimand':'R_prop(j)=sum_{k != j}{E[X_k] - E[X_k | X_j=0]} = R_total(j) - E[X_j].','direct_component':'R_direct(j)=E[X_j].','secondary_cross_domain_estimand':'R_cross(j)=sum_{k: domain(k) != domain(j)}{E[X_k]-E[X_k|X_j=0]}.','secondary_same_domain_estimand':'R_same_other(j)=R_prop(j)-R_cross(j).','credibility_gate':'credible propagation iff derivation bootstrap percentile 95% CI lower bound for R_prop > 0 AND independent 2017–2018 validation R_prop > 0.','uncertain_rule':'If derivation and validation R_prop have the same nonzero direction but the derivation bootstrap 95% CI includes 0, classify as directionally reproducible but uncertain and abstain from a credibility claim.','nonreplication_rule':'If derivation and validation R_prop have opposite directions, classify as non-replicating and abstain.','null_rule':'If both derivation and validation |R_prop| <= 1e-8, classify as no detectable propagation and abstain.','causal_boundary':'All clamped-state contrasts remain associational/model-implied conditional contrasts, not do-intervention effects or treatment effects.','bootstrap':{'B':B,'seed':SEED,'regularization':'fixed at derivation-selected nodewise C, unchanged from frozen Phase 3'},'network_model':'unchanged from frozen Phase 3: nodewise L1 logistic pseudolikelihood; EBIC gamma=0.5 for original selection; AND symmetrization; exact 2^13 state enumeration.','data_and_split':'unchanged: NHANES 2015–2016 derivation, 2017–2018 untouched temporal validation, age >=65, same 13 nodes and complete-case eligibility.','analysis_order_note':'This amendment was locked before calculating the revised R_prop bootstrap distribution in this execution. It is not claimed to have been prespecified before the original R_total results were inspected.'}
canon=json.dumps(amendment,sort_keys=True,separators=(',',':')).encode(); amendment['amendment_sha256']=hashlib.sha256(canon).hexdigest(); (OUT/'protocol_amendment_v2_propagation_estimand.json').write_text(json.dumps(amendment,indent=2,ensure_ascii=False),encoding='utf-8'); print('AMENDMENT_LOCKED',amendment['amendment_sha256'],flush=True)
def fit_logit(X,y,C):
    if np.unique(y).size<2:
        p0=(y.sum()+0.5)/(len(y)+1.0); return np.zeros(X.shape[1]),math.log(p0/(1-p0))
    m=LogisticRegression(penalty='l1',solver='liblinear',C=float(C),fit_intercept=True,max_iter=5000,tol=1e-8,random_state=SEED); m.fit(X,y); return m.coef_[0].astype(float),float(m.intercept_[0])
def fit_fixed(df,C):
    Xall=df[NODES].to_numpy(float); D=np.zeros((P,P)); h=np.zeros(P)
    for i in range(P):
        idx=[j for j in range(P) if j!=i]; co,inter=fit_logit(Xall[:,idx],Xall[:,i].astype(int),C[i]); D[i,idx]=co; h[i]=inter
    J=np.zeros((P,P))
    for i in range(P):
        for j in range(i+1,P):
            a,b=D[i,j],D[j,i]
            if abs(a)>ZERO_TOL and abs(b)>ZERO_TOL: J[i,j]=J[j,i]=(a+b)/2
    return J,h
ST=np.array(list(product([0.,1.],repeat=P)),dtype=float); DEP=np.array([i for i,n in enumerate(NODES) if DOMAINS[n]=='depression']); SLP=np.array([i for i,n in enumerate(NODES) if DOMAINS[n]=='sleep'])
def perturb(J,h):
    en=ST@h+0.5*np.sum((ST@J)*ST,axis=1); pr=np.exp(en-logsumexp(en)); marg=pr@ST; bt=float(marg.sum()); bd=float(marg[DEP].sum()); bs=float(marg[SLP].sum()); arr=[]
    for j,n in enumerate(NODES):
        mask=ST[:,j]==0; pc=pr[mask]; pc/=pc.sum(); cm=pc@ST[mask]; rtot=bt-float(cm.sum()); direct=float(marg[j]); rprop=rtot-direct; rcross=(bd-float(cm[DEP].sum())) if DOMAINS[n]=='sleep' else (bs-float(cm[SLP].sum())); arr.append((n,DOMAINS[n],direct,rtot,rprop,rcross,rprop-rcross))
    return pd.DataFrame(arr,columns=['node','domain','R_direct','R_total','R_prop','R_cross','R_same_other'])
Jd=np.load(BASE/'J_derivation.npy'); hd=np.load(BASE/'h_derivation.npy'); Jv=np.load(BASE/'J_validation.npy'); hv=np.load(BASE/'h_validation.npy'); pd0=perturb(Jd,hd); pv0=perturb(Jv,hv); pd0.insert(0,'cycle','2015-2016'); pv0.insert(0,'cycle','2017-2018'); pd0.to_csv(OUT/'revised_perturbation_derivation.csv',index=False); pv0.to_csv(OUT/'revised_perturbation_validation.csv',index=False); max_identity=max(np.max(np.abs(pd0.R_total-(pd0.R_direct+pd0.R_prop))),np.max(np.abs(pv0.R_total-(pv0.R_direct+pv0.R_prop)))); print('POINT_ESTIMATES_READY',max_identity,flush=True)
der=pd.read_csv(BASE/'analysis_ready_2015_2016.csv'); C=pd.read_csv(BASE/'node_metrics_derivation.csv')['selected_C'].to_numpy(float); rng=np.random.default_rng(SEED); n=len(der); Rprop=np.zeros((B,P)); Rcross=np.zeros((B,P)); Rdirect=np.zeros((B,P)); start=time.time()
for b in range(B):
    idx=rng.integers(0,n,size=n); J,h=fit_fixed(der.iloc[idx].reset_index(drop=True),C); t=perturb(J,h); Rprop[b]=t.R_prop.to_numpy(); Rcross[b]=t.R_cross.to_numpy(); Rdirect[b]=t.R_direct.to_numpy();
    if (b+1)%25==0: print(f'BOOT {b+1}/{B} elapsed={time.time()-start:.1f}s',flush=True)
rep=pd.DataFrame(Rprop,columns=[f'R_prop__{n}' for n in NODES]); rep.insert(0,'bootstrap_id',np.arange(1,B+1)); rep.to_csv(OUT/'bootstrap_R_prop_replicates.csv',index=False)
rows=[]
for i,nm in enumerate(NODES):
    x=Rprop[:,i]; xc=Rcross[:,i]; xd=Rdirect[:,i]; rows.append({'node':nm,'domain':DOMAINS[nm],'R_prop_boot_mean':float(x.mean()),'R_prop_boot_median':float(np.median(x)),'R_prop_boot_q025':float(np.quantile(x,.025)),'R_prop_boot_q975':float(np.quantile(x,.975)),'P_R_prop_gt0':float(np.mean(x>0)),'R_cross_boot_mean':float(xc.mean()),'R_cross_boot_q025':float(np.quantile(xc,.025)),'R_cross_boot_q975':float(np.quantile(xc,.975)),'P_R_cross_gt0':float(np.mean(xc>0)),'R_direct_boot_mean':float(xd.mean()),'R_direct_boot_q025':float(np.quantile(xd,.025)),'R_direct_boot_q975':float(np.quantile(xd,.975))})
bn=pd.DataFrame(rows); bn.to_csv(OUT/'bootstrap_revised_node_results.csv',index=False); dx=pd0.set_index('node'); vx=pv0.set_index('node'); bx=bn.set_index('node'); cred=[]
for n0 in NODES:
    rd=float(dx.loc[n0,'R_prop']); rv=float(vx.loc[n0,'R_prop']); lo=float(bx.loc[n0,'R_prop_boot_q025']); hi=float(bx.loc[n0,'R_prop_boot_q975']); pgt=float(bx.loc[n0,'P_R_prop_gt0'])
    if abs(rd)<=ZERO_TOL and abs(rv)<=ZERO_TOL: cat='no detectable propagation'; decision='abstain'
    elif lo>0 and rv>0: cat='credible propagation'; decision='propagation-supported'
    elif np.sign(rd)==np.sign(rv) and np.sign(rd)!=0: cat='directionally reproducible but uncertain'; decision='abstain'
    else: cat='non-replicating'; decision='abstain'
    cred.append({'node':n0,'domain':DOMAINS[n0],'R_prop_derivation':rd,'R_prop_validation':rv,'R_prop_validation_minus_derivation':rv-rd,'R_prop_boot_q025':lo,'R_prop_boot_q975':hi,'P_R_prop_gt0':pgt,'R_cross_derivation':float(dx.loc[n0,'R_cross']),'R_cross_validation':float(vx.loc[n0,'R_cross']),'R_direct_derivation':float(dx.loc[n0,'R_direct']),'credibility_category_v2':cat,'decision_v2':decision})
cred=pd.DataFrame(cred); cred.to_csv(OUT/'revised_propagation_credibility.csv',index=False); sp=lambda a,b: float(spearmanr(a,b).statistic); rank_r=sp(dx.loc[NODES,'R_prop'],vx.loc[NODES,'R_prop']); cross_r=sp(dx.loc[NODES,'R_cross'],vx.loc[NODES,'R_cross']); sign_conc=float(np.mean(np.sign(dx.loc[NODES,'R_prop'])==np.sign(vx.loc[NODES,'R_prop']))); top3d=list(dx.R_prop.nlargest(3).index); top3v=list(vx.R_prop.nlargest(3).index); jacc=len(set(top3d)&set(top3v))/len(set(top3d)|set(top3v)); summary={'status':'COMPLETE','version':'v2.0-propagation-estimand','amendment_sha256':amendment['amendment_sha256'],'R_prop_rank_spearman':rank_r,'R_cross_rank_spearman':cross_r,'R_prop_direction_concordance':sign_conc,'top3_R_prop_derivation':top3d,'top3_R_prop_validation':top3v,'top3_R_prop_jaccard':jacc,'credible_nodes':cred.loc[cred.decision_v2=='propagation-supported','node'].tolist(),'abstained_nodes':cred.loc[cred.decision_v2=='abstain',['node','credibility_category_v2']].to_dict('records'),'n_credible':int((cred.decision_v2=='propagation-supported').sum()),'n_abstain':int((cred.decision_v2=='abstain').sum()),'decomposition_identity_max_abs_error':float(max_identity),'interpretation':'R_prop is model-implied propagation excluding the directly clamped node. It remains associational and noncausal.'}; (OUT/'revised_phase4_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf-8'); print('SUMMARY',json.dumps(summary,ensure_ascii=False),flush=True)
