"""E6: per-basemul recovery and the path to full-key extraction (reference).
The ML-KEM polynomial multiplication is a sequence of structurally identical Montgomery
multiplications. We find which multiplications the capture exposes, and for each train a
dedicated CNN on the reference-native reduced-product (fqmul) label, then attack it on the
fixed-key set. We also test ONE coefficient-agnostic model pooled over the exposed
multiplications. If each exposed multiplication is recovered, full-key recovery is a
repetition of an identical per-basemul attack, bounded only by how many the dataset captures.
Reads the dataset zip directly.
"""
import os, io, time, zipfile, numpy as np, torch, torch.nn as nn, json
Q=3329; RINV=pow(65536,-1,Q); _HW=np.array([bin(i).count('1') for i in range(1<<12)],np.int64)
ZIP=r'G:\final-paper\data\download\d0nj0n_mlkem_dataset.zip'
OUT=r'G:\final-paper\finalsem-paper\results\E6_fullkey'; os.makedirs(OUT,exist_ok=True)
RB='d0nj0n_mlkem_dataset/pqm4-ref/ref/'; dev='cpu'; NC=13; W=200; NCOEF=256; PROF_FILES=(0,1)
log=lambda *a: print('[%s][E6]'%time.strftime('%H:%M:%S'),*a,flush=True)
z=zipfile.ZipFile(ZIP)
def zl(n):
    with z.open(n) as f: return np.load(io.BytesIO(f.read()))
def dec(m): lo=m[:,0::2].astype(np.int64); hi=m[:,1::2].astype(np.int64); return (lo|(hi<<8))%Q
def fqmul(x,y): return _HW[(x.astype(np.int64)*y.astype(np.int64)%Q)*RINV%Q]   # reduced product HW (13 cls)
def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(2))
def build(): return nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,7),nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,NC))
def win(T,p): a=max(0,p-W//2); return T[:,a:a+W]
def train(model,X,Y,ep=25):
    opt=torch.optim.Adam(model.parameters(),1e-3); lf=nn.CrossEntropyLoss(); Xt=torch.tensor(X); Yt=torch.tensor(Y); bs=256
    for _ in range(ep):
        perm=torch.randperm(len(X))
        for i in range(0,len(X),bs):
            idx=perm[i:i+bs]; opt.zero_grad(); lf(model(Xt[idx].unsqueeze(1)),Yt[idx]).backward(); opt.step()
    model.eval(); return model
def ge(model,Xk,known_k,truek):
    Na=len(Xk)
    with torch.no_grad():
        lp=np.concatenate([torch.log_softmax(model(torch.tensor(Xk[i:i+1024]).unsqueeze(1)),1).numpy() for i in range(0,Na,1024)])
    cand=np.arange(Q); pm=fqmul(np.repeat(cand[:,None],Na,1),np.repeat(known_k[None,:],Q,0))
    contrib=lp[np.arange(Na)[None,:],pm]; accs=[]
    for _ in range(20):
        pr=np.random.permutation(Na); cum=np.cumsum(contrib[:,pr],1); accs.append((cum>cum[truek][None,:]).sum(0))
    g=np.mean(accs,0); ttd=-1
    for idx in np.where(g<=0.5)[0]:
        if (g[idx:]<=0.5).all(): ttd=int(idx)+1; break
    return float(g[-1]),ttd

t0=time.time()
Tp=np.concatenate([zl(RB+'variable_key/leakages/traces_%d.npy'%i).astype(np.float32) for i in PROF_FILES])
ap=np.concatenate([dec(zl(RB+'variable_key/metadata/mult_a_%d.npy'%i)) for i in PROF_FILES])
bp=np.concatenate([dec(zl(RB+'variable_key/metadata/mult_b_%d.npy'%i)) for i in PROF_FILES])
Ta=zl(RB+'fixed_key/leakages/traces_0.npy').astype(np.float32)
aa=dec(zl(RB+'fixed_key/metadata/mult_a_0.npy')); ba=dec(zl(RB+'fixed_key/metadata/mult_b_0.npy'))
av=np.mean([len(np.unique(aa[:,k])) for k in range(NCOEF)]); bv=np.mean([len(np.unique(ba[:,k])) for k in range(NCOEF)])
if av<=bv: known=ba; truekey=aa[0].copy(); sec='a'
else:      known=aa; truekey=ba[0].copy(); sec='b'
log('profiling',Tp.shape,'attack',Ta.shape,'secret operand',sec)
Tsc=Tp-Tp.mean(0,keepdims=True); tn=np.sqrt((Tsc*Tsc).sum(0))+1e-9; pois={}; corr={}
for k in range(NCOEF):
    m=fqmul(ap[:,k],bp[:,k]).astype(float); m=m-m.mean()
    r=np.abs(Tsc.T.dot(m))/(tn*np.sqrt((m*m).sum())+1e-9); pois[k]=int(np.argmax(r)); corr[k]=float(r.max())
leak=[k for k in range(NCOEF) if corr[k]>0.10]
log('exposed multiplications (reduced-label CPA>0.10): %s corrs %s'%(leak,[round(corr[k],2) for k in leak]))
mu=Tp.mean(0,keepdims=True)  # placeholder; per-coef standardisation below
per={}
# ---- dedicated model per exposed multiplication ----
for k in leak:
    Xp=win(Tp,pois[k]); m0=Xp.mean(0,keepdims=True); s0=Xp.std(0,keepdims=True)+1e-8; Xpn=((Xp-m0)/s0).astype(np.float32)
    Y=fqmul(ap[:,k],bp[:,k]).astype(np.int64)
    torch.manual_seed(0); model=build(); model(torch.zeros(2,1,W)); train(model,Xpn,Y)
    Xk=((win(Ta,pois[k])-m0)/s0).astype(np.float32)
    g,ttd=ge(model,Xk,known[:,k],truekey[k])
    per[int(k)]={'true':int(truekey[k]),'poi':pois[k],'cpa':round(corr[k],3),'ge_final':round(g,2),'ttd':ttd,'model':'dedicated'}
    log('coef %d DEDICATED: true=%d CPA=%.2f GE_final=%.2f TTD=%s'%(k,truekey[k],corr[k],g,ttd))
# ---- one coefficient-agnostic model pooled over exposed multiplications ----
Xs=[];Ys=[]
for k in leak:
    Xp=win(Tp,pois[k]); Xs.append((Xp-Xp.mean(0,keepdims=True))/(Xp.std(0,keepdims=True)+1e-8)); Ys.append(fqmul(ap[:,k],bp[:,k]))
Xa=np.concatenate(Xs).astype(np.float32); Ya=np.concatenate(Ys).astype(np.int64)
torch.manual_seed(0); ag=build(); ag(torch.zeros(2,1,W)); train(ag,Xa,Ya)
agn={}
for k in leak:
    Xp=win(Tp,pois[k]); m0=Xp.mean(0,keepdims=True); s0=Xp.std(0,keepdims=True)+1e-8
    Xk=((win(Ta,pois[k])-m0)/s0).astype(np.float32); g,ttd=ge(ag,Xk,known[:,k],truekey[k])
    agn[int(k)]={'ge_final':round(g,2),'ttd':ttd}; log('coef %d AGNOSTIC: GE_final=%.2f TTD=%s'%(k,g,ttd))
res={'exposed_multiplications':leak,'n_exposed':len(leak),
     'dedicated':per,'agnostic_single_model':agn,
     'n_recovered_dedicated':sum(1 for k in leak if per[int(k)]['ttd']>0),
     'n_recovered_agnostic':sum(1 for k in leak if agn[int(k)]['ttd']>0),
     'note':'Capture exposes only the first basemul of the polynomial product. Each exposed '
            'multiplication is structurally identical; full 256-coef key recovery is a repetition '
            'of this per-basemul attack, bounded by capture coverage (here: the first basemul).',
     'minutes':round((time.time()-t0)/60,1)}
json.dump(res,open(os.path.join(OUT,'E6_fullkey.json'),'w'),indent=2)
log('DONE dedicated %d/%d, agnostic %d/%d recovered (%.1f min)'%(res['n_recovered_dedicated'],len(leak),res['n_recovered_agnostic'],len(leak),res['minutes']))
print(json.dumps(res,indent=2))
