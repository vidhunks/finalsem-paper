"""E1 robustness re-measurement (paper-correctness fix).

The original E1 reported TTD=12 from a SINGLE seed using a *first-crossing* TTD
(first trace where GE<=0.5), which catches a transient dip. E6 reported TTD=39 for the
SAME reference coefficient 0 (secret a0=1026) using a *stable* TTD (first trace after which
GE stays <=0.5) averaged over seeds. This script re-measures E1 on its OWN data/recipe
(40k profile / 5k attack, HW(fqmul(a0,b0)) label, 4-block CNN) across 5 seeds, and reports
BOTH TTD definitions so the 12-vs-39 gap is explained and the robust figure is quoted.

Seeds randomize the training init AND the attack-trace ordering (as A5b did).
"""
import os, time, json, numpy as np, torch, torch.nn as nn
Q=3329; RINV=pow(65536,-1,Q); _HW=np.array([bin(i).count('1') for i in range(1<<12)],np.int64)
D=r'G:\final-paper\data\upload2\reference'
OUT=r'G:\final-paper\finalsem-paper\results\E1'; os.makedirs(OUT,exist_ok=True)
SEEDS=[0,1,2,3,4,5,6,7,8,9]; EPOCHS=30; BATCH=256
log=lambda *a: print('[%s][E1ms]'%time.strftime('%H:%M:%S'),*a,flush=True)
def fqmul(x,y): return _HW[(x.astype(np.int64)*y.astype(np.int64)%Q)*RINV%Q]
def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(4))
def build(): return nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,11),blk(64,64,11),
                                  nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,13))

def ttd_first(g):   # original (optimistic) definition: first crossing
    w=np.where(g<=0.5)[0]; return int(w[0])+1 if len(w) else -1
def ttd_stable(g):  # robust definition (E6/A5b): first trace after which GE stays <=0.5
    for idx in np.where(g<=0.5)[0]:
        if (g[idx:]<=0.5).all(): return int(idx)+1
    return -1

def main():
    t0=time.time()
    Xtr=np.load(D+r'\prof_traces.npy').astype(np.float32); a0=np.load(D+r'\prof_a0.npy').reshape(-1)
    b0=np.load(D+r'\prof_b0.npy').reshape(-1); Xat=np.load(D+r'\atk_traces.npy').astype(np.float32)
    bat=np.load(D+r'\atk_b0.npy').reshape(-1); true=int(np.load(D+r'\atk_a0.npy').reshape(-1)[0])
    Ytr=fqmul(a0,b0).astype(np.int64)
    mu=Xtr.mean(0,keepdims=True); sd=Xtr.std(0,keepdims=True)+1e-8
    Xtr=((Xtr-mu)/sd).astype(np.float32); Xat=((Xat-mu)/sd).astype(np.float32)
    Na=len(bat); cand=np.arange(Q)
    pm=fqmul(np.repeat(cand[:,None],Na,1),np.repeat(bat[None,:],Q,0))  # (Q,Na) predicted HW
    log('profile',Xtr.shape,'attack',Xat.shape,'true a0=',true)
    rows=[]
    for s in SEEDS:
        gpath=os.path.join(OUT,'E1_ge_seed%d.npy'%s)
        if os.path.exists(gpath):   # resume: reuse an already-computed seed, recompute TTDs
            g=np.load(gpath); tf=ttd_first(g); ts=ttd_stable(g)
            rows.append({'seed':s,'ge_final':round(float(g[-1]),3),'ttd_first_crossing':tf,'ttd_stable':ts})
            log('seed %d: REUSED GE_final=%.3f TTD_first=%s TTD_stable=%s'%(s,g[-1],tf,ts)); continue
        torch.manual_seed(s); np.random.seed(s)
        net=build(); net(torch.zeros(2,1,Xtr.shape[1]))
        opt=torch.optim.Adam(net.parameters(),1e-3)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS); lf=nn.CrossEntropyLoss()
        Xt=torch.tensor(Xtr); Yt=torch.tensor(Ytr)
        for ep in range(EPOCHS):
            net.train(); perm=torch.randperm(len(Xtr))
            for i in range(0,len(Xtr)-BATCH+1,BATCH):
                idx=perm[i:i+BATCH]; opt.zero_grad(); lf(net(Xt[idx].unsqueeze(1)),Yt[idx]).backward(); opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            lp=np.concatenate([torch.log_softmax(net(torch.tensor(Xat[i:i+1024]).unsqueeze(1)),1).numpy()
                               for i in range(0,Na,1024)])
        contrib=lp[np.arange(Na)[None,:],pm]           # (Q,Na)
        accs=[]
        for _ in range(20):
            pr=np.random.permutation(Na); cum=np.cumsum(contrib[:,pr],1); accs.append((cum>cum[true][None,:]).sum(0))
        g=np.mean(accs,0)
        tf=ttd_first(g); ts=ttd_stable(g)
        rows.append({'seed':s,'ge_final':round(float(g[-1]),3),'ttd_first_crossing':tf,'ttd_stable':ts})
        np.save(os.path.join(OUT,'E1_ge_seed%d.npy'%s),g)
        log('seed %d: GE_final=%.3f  TTD_first=%s  TTD_stable=%s'%(s,g[-1],tf,ts))
        json.dump({'rows':rows},open(os.path.join(OUT,'E1_multiseed.json'),'w'),indent=2)  # partial
    def boot_ci(v,B=10000):   # percentile bootstrap 95% CI of the mean (no scipy dependency)
        if len(v)<2: return (None,None)
        rng=np.random.RandomState(2024); a=np.array(v,float)
        means=a[rng.randint(0,len(a),size=(B,len(a)))].mean(1)
        return (round(float(np.percentile(means,2.5)),2),round(float(np.percentile(means,97.5)),2))
    def stat(key,valid_only=True):
        v=[r[key] for r in rows if (r[key]>0 or not valid_only)]
        if not v: return (None,None,None,None,0,(None,None))
        return (round(float(np.mean(v)),1),round(float(np.std(v)),1),min(v),max(v),len(v),boot_ci(v))
    sm,ss,slo,shi,sn,sci=stat('ttd_stable'); fm,fs,flo,fhi,fn,fci=stat('ttd_first_crossing')
    gfv=[r['ge_final'] for r in rows]
    gfm=round(float(np.mean(gfv)),3); gfs=round(float(np.std(gfv)),3); gfci=boot_ci(gfv)
    res={'experiment':'E1_multiseed','coefficient':0,'true_a0':true,'label':'HW(fqmul(a0,b0))',
         'n_profile':int(len(Ytr)),'n_attack':int(Na),'seeds':SEEDS,'epochs':EPOCHS,'per_seed':rows,
         'ci_method':'percentile bootstrap (10000 resamples) of the mean, 95%',
         'ttd_stable':{'mean':sm,'std':ss,'min':slo,'max':shi,'ci95':sci,'n_recovered':sn,'n_seeds':len(SEEDS)},
         'ttd_first_crossing':{'mean':fm,'std':fs,'min':flo,'max':fhi,'ci95':fci,'n_recovered':fn},
         'ge_final':{'mean':gfm,'std':gfs,'ci95':gfci},
         'note':'Stable TTD is the robust figure (matches E6). The original single-seed first-crossing '
                'TTD=12 was optimistic; it is the first transient dip, not stable disclosure.',
         'minutes':round((time.time()-t0)/60,1)}
    json.dump(res,open(os.path.join(OUT,'E1_multiseed.json'),'w'),indent=2)
    log('DONE stable TTD mean=%s std=%s range=[%s,%s] over %d seeds | first-crossing mean=%s (%.1f min)'
        %(sm,ss,slo,shi,len(SEEDS),fm,res['minutes']))
    print(json.dumps(res,indent=2))

if __name__=='__main__': main()
