"""A2 / C2: cross-implementation transfer via the universal raw-product label.
C1 showed the raw 32-bit product leaks on both reference and pqm4, while the reduced
product leaks only on reference. Here we test the constructive claim: a raw-product model
pretrained on the reference transfers to pqm4 with light fine-tuning, and we measure the
fine-tune cost curve (pqm4 traces needed) vs training pqm4 from scratch. We also confirm a
reduced-product (fqmul) model has no signal to transfer to pqm4.

Traces are POI-cropped to a common width so a single network input spans both captures.
Runs on CPU; several short trainings. Launch after E5.
"""
import os, time, numpy as np, torch, torch.nn as nn, json
Q=3329; RINV=pow(65536,-1,Q)
_HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
OUT=r'G:\final-paper\finalsem-paper\results\A2_transfer'; os.makedirs(OUT,exist_ok=True)
dev='cpu'; torch.manual_seed(0); np.random.seed(0)
REF=r'G:\final-paper\data\upload2\reference'; PQM=r'G:\final-paper\data\upload_pqm4b\reference'
REF_POI, PQM_POI, HW_W = 1676, 2096, 500     # crop +/-500 around each impl's raw-product POI (fits both widths -> equal 1000-sample input)
def log(*a): print('[%s][A2]'%time.strftime('%H:%M:%S'),*a,flush=True)
def crop(T,poi): lo=max(0,poi-HW_W); return T[:,lo:lo+2*HW_W]
def lab_raw(a,b): p=(a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF; return _HW[(p>>16)&0xFFFF]
def lab_red(a,b): return _HW[(a.astype(np.int64)*b.astype(np.int64)%Q)*RINV%Q]
NC=17
def build(w):
    def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(4))
    return nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,11),blk(64,64,11),nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,NC))
def ge(lp,bk,ta,labf,reps=20):
    N=lp.shape[0]; cand=np.arange(Q)
    pm=labf(np.repeat(cand[:,None],N,1),np.repeat(bk[None,:],Q,0))
    contrib=lp[np.arange(N)[None,:],pm]; c=0.0
    for _ in range(reps):
        perm=np.random.permutation(N); cum=np.cumsum(contrib[:,perm],1); c+=(cum>cum[ta][None,:]).sum(0)
    g=c/reps; ttd=next((i+1 for i,v in enumerate(g) if v<=0.5 and all(g[i:]<=0.5)),-1); return g,ttd
def load(dirp,n_prof):
    Xp=np.load(dirp+r'\prof_traces.npy')[:n_prof].astype(np.float32)
    ap=np.load(dirp+r'\prof_a0.npy').reshape(-1)[:n_prof]; bp=np.load(dirp+r'\prof_b0.npy').reshape(-1)[:n_prof]
    Xa=np.load(dirp+r'\atk_traces.npy').astype(np.float32)
    ba=np.load(dirp+r'\atk_b0.npy').reshape(-1); ta=int(np.load(dirp+r'\atk_a0.npy').reshape(-1)[0])
    return Xp,ap,bp,Xa,ba,ta
def norm(Xtr,Xte): mu=Xtr.mean(0,keepdims=True); sd=Xtr.std(0,keepdims=True)+1e-8; return (Xtr-mu)/sd,(Xte-mu)/sd
def train(m,X,y,epochs,lr=1e-3):
    opt=torch.optim.Adam(m.parameters(),lr); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(X); yt=torch.tensor(y); bs=128
    for ep in range(epochs):
        perm=torch.randperm(len(X))
        for i in range(0,len(X),bs):
            idx=perm[i:i+bs]; opt.zero_grad(); lf(m(Xt[idx].unsqueeze(1)),yt[idx]).backward(); opt.step()
    return m
def evalge(m,Xa,ba,ta,labf):
    m.eval()
    with torch.no_grad():
        lp=[]
        for i in range(0,len(Xa),512): lp.append(torch.log_softmax(m(torch.tensor(Xa[i:i+512]).unsqueeze(1)),1).numpy())
    return ge(np.concatenate(lp),ba,ta,labf)

t0=time.time(); res={}
# ---- reference raw-product pretraining (strong: ref leaks raw at 0.62) ----
RXp,Rap,Rbp,RXa,Rba,Rta=load(REF,40000)
RXp=crop(RXp,REF_POI); RXa=crop(RXa,REF_POI); RXp,RXa=norm(RXp,RXa)
w=RXp.shape[1]
ref_raw=build(w).to(dev); ref_raw(torch.zeros(2,1,w)); train(ref_raw,RXp,lab_raw(Rap,Rbp),20)
g,t=evalge(ref_raw,RXa,Rba,Rta,lab_raw); res['reference_raw_selfeval']={'ge_min':float(g.min()),'ttd':t}
log('reference raw model self-GE min %.1f ttd %d'%(g.min(),t))
import copy; ref_state=copy.deepcopy(ref_raw.state_dict())

# ---- pqm4 target ----
PXp,Pap,Pbp,PXa,Pba,Pta=load(PQM,40000)
PXp=crop(PXp,PQM_POI); PXa=crop(PXa,PQM_POI)
# pad/trim to same width as reference crop
if PXp.shape[1]!=w:
    wmin=min(PXp.shape[1],w); PXp=PXp[:,:wmin]; PXa=PXa[:,:wmin]; RXp2=None
PXp,PXa=norm(PXp,PXa)
wp=PXp.shape[1]

# zero-shot: reference-raw model applied directly to pqm4 (only valid if widths match)
if wp==w:
    g,t=evalge(ref_raw,PXa,Pba,Pta,lab_raw); res['zeroshot_ref_raw_on_pqm4']={'ge_min':float(g.min()),'ttd':t}
    log('ZERO-SHOT ref-raw -> pqm4: GE min %.1f ttd %d'%(g.min(),t))

# fine-tune cost curve vs scratch (raw label), and reduced-label scratch baseline
for n in [2000,5000,10000,40000]:
    idx=np.random.permutation(len(PXp))[:n]
    Xn,yn=PXp[idx],lab_raw(Pap[idx],Pbp[idx])
    # scratch
    ms=build(wp).to(dev); ms(torch.zeros(2,1,wp)); train(ms,Xn,yn,15)
    gs,ts=evalge(ms,PXa,Pba,Pta,lab_raw)
    # fine-tuned from reference (if width matches)
    gf=None
    if wp==w:
        mf=build(wp).to(dev); mf(torch.zeros(2,1,wp)); mf.load_state_dict(ref_state); train(mf,Xn,yn,15,lr=5e-4)
        gf,tf=evalge(mf,PXa,Pba,Pta,lab_raw)
    res['pqm4_n%d'%n]={'scratch_ge_min':float(gs.min()),'finetune_ge_min':(float(gf.min()) if gf is not None else None)}
    log('pqm4 n=%d: scratch GE %.1f | finetune GE %s'%(n,gs.min(),('%.1f'%gf.min() if gf is not None else 'n/a')))

# reduced-label baseline on pqm4 (should fail - no signal)
mr=build(wp).to(dev); mr(torch.zeros(2,1,wp)); train(mr,PXp,lab_red(Pap,Pbp),15)
gr,tr=evalge(mr,PXa,Pba,Pta,lab_red); res['pqm4_reduced_label']={'ge_min':float(gr.min()),'ttd':tr}
log('pqm4 REDUCED-label (should fail): GE min %.1f'%gr.min())

res['_meta']={'ref_poi':REF_POI,'pqm4_poi':PQM_POI,'crop_halfwidth':HW_W,'ref_width':w,'pqm4_width':wp,'minutes':round((time.time()-t0)/60,1)}
json.dump(res,open(os.path.join(OUT,'A2_transfer.json'),'w'),indent=2)
log('done %.1f min -> A2_transfer.json'%((time.time()-t0)/60)); print(json.dumps(res,indent=2))
