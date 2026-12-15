"""A5 / C4: does predictor quality move the pqm4 plateau? A4 showed the information is
present (oracle recovers), so the ~190 plateau is a predictor limit. Here we test whether
architecture or ensembling lowers it: baseline CNN, a wider/deeper CNN, an MLP, and an
ensemble of independent CNNs (averaged log-probs). pqm4 raw-product label (hi16), coef 0.
Launch after A2.
"""
import os, time, numpy as np, torch, torch.nn as nn, json
Q=3329; _HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
PQM=r'G:\final-paper\data\upload_pqm4b\reference'; OUT=r'G:\final-paper\finalsem-paper\results\A5_arch'; os.makedirs(OUT,exist_ok=True)
dev='cpu'; NC=17
def log(*a): print('[%s][A5]'%time.strftime('%H:%M:%S'),*a,flush=True)
def lab(a,b): p=(a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF; return _HW[(p>>16)&0xFFFF]
def ge(lp,bk,ta,reps=20):
    N=lp.shape[0]; cand=np.arange(Q); pm=lab(np.repeat(cand[:,None],N,1),np.repeat(bk[None,:],Q,0))
    contrib=lp[np.arange(N)[None,:],pm]; c=0.0
    for _ in range(reps):
        perm=np.random.permutation(N); cum=np.cumsum(contrib[:,perm],1); c+=(cum>cum[ta][None,:]).sum(0)
    return c/reps
def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(4))
def cnn_base(w): return nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,11),blk(64,64,11),nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,NC))
def cnn_big(w): return nn.Sequential(blk(1,32,11),blk(32,64,11),blk(64,128,11),blk(128,128,7),nn.Flatten(),nn.LazyLinear(256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,NC))
def mlp(w): return nn.Sequential(nn.Flatten(),nn.LazyLinear(512),nn.ReLU(),nn.Dropout(0.3),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,NC))
def forward_mlp(m,x): return m(x)      # mlp ignores channel dim
def train(m,X,y,epochs,is_mlp=False,lr=1e-3):
    opt=torch.optim.Adam(m.parameters(),lr); lf=nn.CrossEntropyLoss(); Xt=torch.tensor(X); yt=torch.tensor(y); bs=128
    for ep in range(epochs):
        perm=torch.randperm(len(X))
        for i in range(0,len(X),bs):
            idx=perm[i:i+bs]; xb=Xt[idx] if is_mlp else Xt[idx].unsqueeze(1)
            opt.zero_grad(); lf(m(xb),yt[idx]).backward(); opt.step()
    return m
def evallp(m,Xa,is_mlp=False):
    m.eval()
    with torch.no_grad():
        out=[]
        for i in range(0,len(Xa),512):
            xb=torch.tensor(Xa[i:i+512]); xb=xb if is_mlp else xb.unsqueeze(1)
            out.append(torch.log_softmax(m(xb),1).numpy())
    return np.concatenate(out)
# data
n=40000
Xp=np.load(PQM+r'\prof_traces.npy')[:n].astype(np.float32)
ap=np.load(PQM+r'\prof_a0.npy').reshape(-1)[:n]; bp=np.load(PQM+r'\prof_b0.npy').reshape(-1)[:n]
Xa=np.load(PQM+r'\atk_traces.npy').astype(np.float32); ba=np.load(PQM+r'\atk_b0.npy').reshape(-1); ta=int(np.load(PQM+r'\atk_a0.npy').reshape(-1)[0])
mu=Xp.mean(0,keepdims=True); sd=Xp.std(0,keepdims=True)+1e-8; Xp=(Xp-mu)/sd; Xa=(Xa-mu)/sd; w=Xp.shape[1]
y=lab(ap,bp); res={}; t0=time.time()
for name,ctor,is_mlp,ep in [('cnn_base',cnn_base,False,15),('cnn_big',cnn_big,False,15),('mlp',mlp,True,15)]:
    torch.manual_seed(0); np.random.seed(0)
    m=ctor(w).to(dev); m(torch.zeros(2,w) if is_mlp else torch.zeros(2,1,w)); train(m,Xp,y,ep,is_mlp)
    g=ge(evallp(m,Xa,is_mlp),ba,ta); res[name]=float(g.min()); log('%s GE_min %.1f'%(name,g.min()))
# ensemble of 3 base CNNs (different seeds), average log-probs
lps=[]
for s in range(3):
    torch.manual_seed(s); np.random.seed(s); m=cnn_base(w).to(dev); m(torch.zeros(2,1,w)); train(m,Xp,y,15); lps.append(evallp(m,Xa))
g=ge(np.mean(lps,0),ba,ta); res['ensemble3_cnn']=float(g.min()); log('ensemble3 GE_min %.1f'%g.min())
res['_meta']={'true_a':ta,'baseline_ref_190':190,'minutes':round((time.time()-t0)/60,1)}
json.dump(res,open(os.path.join(OUT,'A5_arch.json'),'w'),indent=2)
log('done %.1f min'%((time.time()-t0)/60)); print(json.dumps(res,indent=2))
