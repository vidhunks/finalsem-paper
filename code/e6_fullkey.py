"""E6: full-key recovery on the reference implementation.
The basemul processes all 256 secret coefficients in one trace (13,000 samples). We train a
single COEFFICIENT-AGNOSTIC CNN on per-coefficient windows pooled across many coefficients
(the hardware op is identical per position), then attack every coefficient of the fixed key
and report how many are recovered and the guessing entropy. Profiling = reference
variable_key; attack = reference fixed_key. Reads the dataset zip directly (no huge extract).
"""
import os, io, time, zipfile, numpy as np, torch, torch.nn as nn, json
import numpy.lib.format as fmt
Q=3329; RINV=pow(65536,-1,Q); _HW=np.array([bin(i).count('1') for i in range(1<<12)],np.int64)
ZIP=r'G:\final-paper\data\download\d0nj0n_mlkem_dataset.zip'
OUT=r'G:\final-paper\finalsem-paper\results\E6_fullkey'; os.makedirs(OUT,exist_ok=True)
dev='cpu'; NC=13; NCOEF=256; W=64          # window per coefficient
N_PROF_COEF=40                              # coefficients pooled for profiling the agnostic model
log=lambda *a: print('[%s][E6]'%time.strftime('%H:%M:%S'),*a,flush=True)
def zload(z,name):
    with z.open(name) as f: return np.load(io.BytesIO(f.read()))
def decode(meta):  # (N,512) uint8 -> (N,256) coeff values mod q
    lo=meta[:,0::2].astype(np.int64); hi=meta[:,1::2].astype(np.int64); return (lo|(hi<<8))%Q
def fqmul(a,b): return _HW[(a.astype(np.int64)*b.astype(np.int64)%Q)*RINV%Q]
def build(w):
    def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(2))
    return nn.Sequential(blk(1,16,7),blk(16,32,7),blk(32,64,5),nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,NC))

t0=time.time(); z=zipfile.ZipFile(ZIP)
RB='d0nj0n_mlkem_dataset/pqm4-ref/ref/'
# ---- load profiling (variable key) file 0 and attack (fixed key) file 0 ----
log('loading traces (variable + fixed, file 0)...')
Tp=zload(z,RB+'variable_key/leakages/traces_0.npy').astype(np.float32)   # (10000,13000)
ap=decode(zload(z,RB+'variable_key/metadata/mult_a_0.npy')); bp=decode(zload(z,RB+'variable_key/metadata/mult_b_0.npy'))
Ta=zload(z,RB+'fixed_key/leakages/traces_0.npy').astype(np.float32)
aa=decode(zload(z,RB+'fixed_key/metadata/mult_a_0.npy')); ba=decode(zload(z,RB+'fixed_key/metadata/mult_b_0.npy'))
S=Tp.shape[1]
# auto-detect which operand is the fixed secret in the attack (fixed_key) capture
av=np.mean([len(np.unique(aa[:,k])) for k in range(NCOEF)]); bv=np.mean([len(np.unique(ba[:,k])) for k in range(NCOEF)])
if av<=bv: sec_a,know_a='a','b'; known=ba; truekey=aa[0].copy()
else:      sec_a,know_a='b','a'; known=aa; truekey=ba[0].copy()
log('traces',Tp.shape,'| mean-uniques a %.1f b %.1f -> secret=%s known=%s'%(av,bv,sec_a,know_a))
assert (av<=5 or bv<=5),'neither operand is fixed in the attack capture (both vary)'

# ---- locate each coefficient's POI by CPA on profiling ----
def poi_of(k):
    y=fqmul(ap[:,k],bp[:,k]).astype(float); m=y-y.mean()
    lo=max(0,int(k/NCOEF*S)-120); hi=min(S,int((k+1)/NCOEF*S)+120)
    seg=Tp[:,lo:hi]; sc=seg-seg.mean(0)
    r=np.abs((sc*m[:,None]).sum(0))/(np.sqrt((sc*sc).sum(0))*np.sqrt((m*m).sum())+1e-9)
    return lo+int(np.argmax(r)), float(r.max())
pois=[]; corrs=[]
for k in range(NCOEF):
    p,c=poi_of(k); pois.append(p); corrs.append(c)
pois=np.array(pois); corrs=np.array(corrs)
log('located 256 POIs | leak-corr median %.3f max %.3f (if ~0, operand decode/POI is wrong)'%(np.median(corrs),corrs.max()))
def win(T,poi): a=max(0,poi-W//2); return T[:,a:a+W]
# ---- train coefficient-agnostic model on pooled windows from N_PROF_COEF coefficients ----
Xs=[]; Ys=[]
sel=np.linspace(0,NCOEF-1,N_PROF_COEF).astype(int)
for k in sel:
    w=win(Tp,pois[k]); Xs.append(w); Ys.append(fqmul(ap[:,k],bp[:,k]))
X=np.concatenate(Xs); Y=np.concatenate(Ys).astype(np.int64)
mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-8; X=(X-mu)/sd
log('pooled profiling set',X.shape,'training agnostic model...')
m=build(X.shape[1]).to(dev); m(torch.zeros(2,1,X.shape[1]))
opt=torch.optim.Adam(m.parameters(),1e-3); lf=nn.CrossEntropyLoss()
Xt=torch.tensor(X); Yt=torch.tensor(Y); bs=256
for ep in range(12):
    perm=torch.randperm(len(X))
    for i in range(0,len(X),bs):
        idx=perm[i:i+bs]; opt.zero_grad(); lf(m(Xt[idx].unsqueeze(1)),Yt[idx]).backward(); opt.step()
log('trained. attacking all 256 coefficients of the fixed key...')
# ---- attack every coefficient ----
m.eval(); cand=np.arange(Q); recovered=0; ranks=[]; ttds=[]
Na=Ta.shape[0]
for k in range(NCOEF):
    Xk=(win(Ta,pois[k])-mu)/sd
    with torch.no_grad():
        lp=[]
        for i in range(0,Na,1024): lp.append(torch.log_softmax(m(torch.tensor(Xk[i:i+1024]).unsqueeze(1)),1).numpy())
        lp=np.concatenate(lp)
    pm=_HW[(np.outer(cand,known[:,k])%Q)*RINV%Q]   # (Q,Na) predicted HW per secret candidate
    contrib=lp[np.arange(Na)[None,:],pm]
    cum=np.cumsum(contrib,1)                        # (Q,Na) cumulative log-prob per candidate
    rank_curve=(cum>cum[truekey[k]][None,:]).sum(0) # (Na,) rank of true coeff vs #traces (vectorised)
    r_final=int(rank_curve[-1]); ranks.append(r_final)
    ttd=-1
    for idx in np.where(rank_curve==0)[0]:
        if (rank_curve[idx:]==0).all(): ttd=int(idx)+1; break
    ttds.append(ttd)
    if r_final==0: recovered+=1
    if k<5 or k%32==0: log('coef %3d: final rank %d, TTD %s'%(k,r_final,ttd))
ranks=np.array(ranks); ok_ttd=[t for t in ttds if t>0]
res={'coefs':NCOEF,'recovered_rank1':int(recovered),'median_final_rank':float(np.median(ranks)),
     'mean_final_rank':float(ranks.mean()),'median_TTD':(float(np.median(ok_ttd)) if ok_ttd else None),
     'n_profile_coef':N_PROF_COEF,'window':W,'minutes':round((time.time()-t0)/60,1)}
json.dump(res,open(os.path.join(OUT,'E6_fullkey.json'),'w'),indent=2)
log('DONE: %d/256 coefficients recovered to rank 1; median TTD %s (%.1f min)'%(recovered,res['median_TTD'],res['minutes']))
print(json.dumps(res,indent=2))
