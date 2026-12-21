"""Reference MLP baseline for the E2 comparison table (referee ask: add an MLP alongside
CNN/CPA/template). Same reference data and label as E1 (HW(fqmul(a0,b0)), 13 classes),
same profiled attack and GE machinery. Reports GE@20, GE@100, stable TTD and GE_final so
the row is directly comparable to the CNN/template/CPA rows (all reference, same metric).
"""
import os, time, json, numpy as np, torch, torch.nn as nn
Q=3329; RINV=pow(65536,-1,Q); _HW=np.array([bin(i).count('1') for i in range(1<<12)],np.int64)
D=r'G:\final-paper\data\upload2\reference'; OUT=r'G:\final-paper\finalsem-paper\results\E2_dl_vs_classical'
os.makedirs(OUT,exist_ok=True); EPOCHS=40; BATCH=256; SEED=0
log=lambda *a: print('[%s][E2-MLP]'%time.strftime('%H:%M:%S'),*a,flush=True)
def fqmul(x,y): return _HW[(x.astype(np.int64)*y.astype(np.int64)%Q)*RINV%Q]
def ttd_stable(g):
    for i in np.where(g<=0.5)[0]:
        if (g[i:]<=0.5).all(): return int(i)+1
    return -1

def main():
    t0=time.time(); torch.manual_seed(SEED); np.random.seed(SEED)
    Xtr=np.load(D+r'\prof_traces.npy').astype(np.float32); a0=np.load(D+r'\prof_a0.npy').reshape(-1)
    b0=np.load(D+r'\prof_b0.npy').reshape(-1); Xat=np.load(D+r'\atk_traces.npy').astype(np.float32)
    bat=np.load(D+r'\atk_b0.npy').reshape(-1); true=int(np.load(D+r'\atk_a0.npy').reshape(-1)[0])
    Ytr=fqmul(a0,b0).astype(np.int64)
    mu=Xtr.mean(0,keepdims=True); sd=Xtr.std(0,keepdims=True)+1e-8
    Xtr=((Xtr-mu)/sd).astype(np.float32); Xat=((Xat-mu)/sd).astype(np.float32)
    S=Xtr.shape[1]
    net=nn.Sequential(nn.Flatten(),nn.Linear(S,256),nn.ReLU(),nn.Dropout(0.2),
                      nn.Linear(256,128),nn.ReLU(),nn.Linear(128,13))
    opt=torch.optim.Adam(net.parameters(),1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(Xtr); Yt=torch.tensor(Ytr)
    for ep in range(EPOCHS):
        net.train(); perm=torch.randperm(len(Xtr))
        for i in range(0,len(Xtr)-BATCH+1,BATCH):
            idx=perm[i:i+BATCH]; opt.zero_grad(); lf(net(Xt[idx]),Yt[idx]).backward(); opt.step()
        if ep%10==0: log('epoch',ep)
    net.eval()
    with torch.no_grad():
        lp=np.concatenate([torch.log_softmax(net(torch.tensor(Xat[i:i+1024])),1).numpy() for i in range(0,len(Xat),1024)])
    Na=len(bat); cand=np.arange(Q)
    pm=fqmul(np.repeat(cand[:,None],Na,1),np.repeat(bat[None,:],Q,0))
    contrib=lp[np.arange(Na)[None,:],pm]; accs=[]
    for _ in range(20):
        pr=np.random.permutation(Na); cum=np.cumsum(contrib[:,pr],1); accs.append((cum>cum[true][None,:]).sum(0))
    g=np.mean(accs,0); ts=ttd_stable(g)
    res={'method':'MLP','impl':'reference','label':'HW(fqmul(a0,b0))','true_a0':true,
         'n_profile':int(len(Ytr)),'n_attack':int(Na),'seed':SEED,
         'ge_at_20':round(float(g[min(19,Na-1)]),2),'ge_at_100':round(float(g[min(99,Na-1)]),2),
         'ge_final':round(float(g[-1]),2),'ttd_stable':ts,'minutes':round((time.time()-t0)/60,1)}
    np.save(os.path.join(OUT,'E2_mlp_ge.npy'),g)
    json.dump(res,open(os.path.join(OUT,'E2_mlp.json'),'w'),indent=2)
    log('DONE',res); print(json.dumps(res,indent=2))

if __name__=='__main__': main()
