import numpy as np, glob, json
Q=3329; RINV=pow(65536,-1,Q)
_HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
def hwfq(a,b): return _HW[(a.astype(np.int64)*b.astype(np.int64)%Q)*RINV%Q]
D=r'G:\final-paper\data\upload2\reference'
Xp=np.load(D+r'\prof_traces.npy').astype(np.float64)
ap=np.load(D+r'\prof_a0.npy').reshape(-1); bp=np.load(D+r'\prof_b0.npy').reshape(-1)
Xa=np.load(D+r'\atk_traces.npy').astype(np.float64)
ba=np.load(D+r'\atk_b0.npy').reshape(-1); true=int(np.load(D+r'\atk_a0.npy').reshape(-1)[0])
yp=hwfq(ap,bp); N=Xa.shape[0]
m=yp-yp.mean(); Tc=Xp-Xp.mean(0); r=(Tc*m[:,None]).sum(0)/(np.sqrt((Tc*Tc).sum(0))*np.sqrt((m*m).sum())+1e-9)
POI=np.argsort(-np.abs(r))[:30]
cand=np.arange(Q); predHW=_HW[(np.outer(cand,ba)%Q)*RINV%Q]  # (Q,N)

def cum_ge_additive(contrib, reps=100):
    # contrib (Q,N) additive per-trace evidence; smooth GE vs #traces (full curve)
    ge=np.zeros(N)
    for _ in range(reps):
        perm=np.random.permutation(N); cum=np.cumsum(contrib[:,perm],axis=1)
        ge+=(cum>cum[true][None,:]).sum(0)
    return ge/reps

# --- Template (profiled LDA on HW(fqmul)) : additive log-likelihood ---
mu=Xp[:,POI].mean(0); sd=Xp[:,POI].std(0)+1e-9
Xpp=(Xp[:,POI]-mu)/sd; Xap=(Xa[:,POI]-mu)/sd; K=13; P=len(POI)
means=np.full((K,P),np.nan)
for k in range(K):
    sel=Xpp[yp==k]
    if len(sel)>=3: means[k]=sel.mean(0)
gm=np.nanmean(means,0); means=np.where(np.isnan(means),gm,means)
Sig=np.cov(Xpp.T)+1e-3*np.eye(P); Si=np.linalg.inv(Sig)
LP=np.zeros((N,K))
for k in range(K):
    d=Xap-means[k]; LP[:,k]=-0.5*np.einsum('ij,jk,ik->i',d,Si,d)
LP-=LP.max(1,keepdims=True); LP-=np.log(np.exp(LP).sum(1,keepdims=True)+1e-12)
GEt=cum_ge_additive(LP[np.arange(N)[None,:],predHW], reps=100)

# --- CPA (non-profiled correlation), cumulative over prefixes ---
grid=[2,3,5,8,12,20,30,50,75,100,150,200,300,500,1000,2000,5000]
Tpoi=Xa[:,POI]; M=predHW.astype(np.float64)
def cpa_ge():
    out={}
    for Nn in grid:
        if Nn>N: continue
        acc=0.0;R=15
        for _ in range(R):
            idx=np.random.permutation(N)[:Nn]; Ms=M[:,idx]-M[:,idx].mean(1,keepdims=True)
            mn=np.sqrt((Ms*Ms).sum(1))+1e-12; Tp=Tpoi[idx]-Tpoi[idx].mean(0); tn=np.sqrt((Tp*Tp).sum(0))+1e-12
            corr=(Ms@Tp)/(mn[:,None]*tn[None,:]); score=np.abs(corr).max(1); acc+=(score>score[true]).sum()
        out[Nn]=acc/R
    return out
GEc=cpa_ge()

dl=sorted(glob.glob(r'G:\final-paper\output_E1\out\results\*_ge.npy')); GEdl=np.load(dl[-1])
def ttd_stable(curve_vals, xs):
    # smallest x after which GE stays <=0.5
    arr=list(zip(xs,curve_vals))
    for i,(x,v) in enumerate(arr):
        if all(w<=0.5 for _,w in arr[i:]): return x
    return -1
dl_ttd=ttd_stable(GEdl, np.arange(1,len(GEdl)+1))
t_ttd=ttd_stable(GEt, np.arange(1,len(GEt)+1))
gx=[g for g in grid if g<=N]; c_ttd=ttd_stable([GEc[g] for g in gx], gx)
print('reference true a0=%d  max|r(HW fqmul)|=%.3f'%(true,np.abs(r).max()))
print('%-26s %-10s %s'%('method','TTD','GE@20 / GE@100'))
print('%-26s %-10s %.1f / %.1f'%('Deep learning (E1 CNN)',dl_ttd,GEdl[min(19,N-1)],GEdl[min(99,N-1)]))
print('%-26s %-10s %.1f / %.1f'%('Template (classical)',t_ttd,GEt[min(19,N-1)],GEt[min(99,N-1)]))
print('%-26s %-10s %.1f / %.1f'%('CPA (classical)',c_ttd,GEc.get(20,float("nan")),GEc.get(100,float("nan"))))

res={'true_a0':true,'ref_maxcorr':float(np.abs(r).max()),
     'ttd_dl':int(dl_ttd),'ttd_template':int(t_ttd),'ttd_cpa':int(c_ttd),
     'note':'TTD = smallest #traces after which guessing entropy stays <=0.5 (stable recovery)',
     'GE20_dl':float(GEdl[min(19,N-1)]),'GE100_dl':float(GEdl[min(99,N-1)]),
     'GE20_tpl':float(GEt[min(19,N-1)]),'GE100_tpl':float(GEt[min(99,N-1)]),
     'GE_cpa':{str(g):float(GEc[g]) for g in gx}}
json.dump(res, open(r'G:\final-paper\output_E1\E2_comparison.json','w'), indent=2)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(7.6,4.5))
ax.plot(np.arange(1,len(GEdl)+1),GEdl,label='Deep learning (E1 CNN) — TTD %d'%dl_ttd,color='#1f77b4',lw=2)
ax.plot(np.arange(1,len(GEt)+1),GEt,label='Template attack — TTD %d'%t_ttd,color='#ff7f0e',lw=1.6)
ax.plot(gx,[GEc[g] for g in gx],'-s',ms=3,label='CPA — TTD %s'%('>%d'%N if c_ttd<0 else c_ttd),color='#2ca02c')
ax.axhline(0.5,color='k',ls=':',lw=.8,label='key recovered (GE<=0.5)')
ax.set_xscale('log'); ax.set_xlabel('attack traces (log)'); ax.set_ylabel('guessing entropy')
ax.set_title('E2: deep learning vs classical attacks (reference implementation)')
ax.legend(fontsize=8); ax.grid(alpha=.3,which='both'); fig.tight_layout()
fig.savefig(r'G:\final-paper\output_E1\E2_comparison.png',dpi=130); print('saved plot+json')
