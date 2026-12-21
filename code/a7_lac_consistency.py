"""A7 (referee Idea 3): Leakage Attribution Consistency (LAC) -- turn the A1 saliency map into
a measured criterion. For a trained model, the attribution region A = top-k salient samples;
the physical leakage region L = top-k |CPA| samples. We report:
  - FIDELITY  IoU(A, L): does the model attend to the physically-leaking samples?
  - STABILITY mean pairwise IoU(A_i, A_j) across independent training seeds.
A high LAC means the network's decision rests on the real leakage, not a spurious feature.
Fidelity for both implementations uses the existing A1 saliency/CPA vectors; stability trains
a few extra reference models. Builds directly on A1 (which already reported corr(saliency,CPA)).
"""
import os, json, time, numpy as np, torch, torch.nn as nn
Q=3329; RINV=pow(65536,-1,Q); _HW=np.array([bin(i).count('1') for i in range(1<<12)],np.int64)
R=r'G:\final-paper\finalsem-paper\results'; A1=os.path.join(R,'A1_attribution')
OUT=os.path.join(R,'A7_lac'); os.makedirs(OUT,exist_ok=True)
REF=r'G:\final-paper\data\upload2\reference'; K=3; EP=12; NSUB=12000; TOPK_FRAC=0.02
log=lambda *a: print('[%s][A7]'%time.strftime('%H:%M:%S'),*a,flush=True)
def topk_set(v,frac):
    k=max(1,int(len(v)*frac)); return set(np.argsort(v)[-k:].tolist())
def iou(a,b): return len(a&b)/max(1,len(a|b))
def hw_fqmul(a,b): return _HW[(a.astype(np.int64)*b.astype(np.int64)%Q)*RINV%Q]
def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(4))
def build(): return nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,11),blk(64,64,11),
                                  nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,13))
def saliency(net,X):   # mean |d logit_pred / d input| over a sample of traces
    net.eval(); xs=torch.tensor(X[:512],requires_grad=True)
    out=net(xs.unsqueeze(1)); out[np.arange(len(xs)),out.argmax(1)].sum().backward()
    return xs.grad.abs().mean(0).detach().numpy()

if __name__=='__main__':
    t0=time.time()
    cpa_ref=np.load(os.path.join(A1,'E1_reference_cpa.npy')); sal_ref=np.load(os.path.join(A1,'E1_reference_saliency.npy'))
    cpa_pq=np.load(os.path.join(A1,'E3_pqm4_cpa.npy'));       sal_pq=np.load(os.path.join(A1,'E3_pqm4_saliency.npy'))
    Lref=topk_set(cpa_ref,TOPK_FRAC); Lpq=topk_set(cpa_pq,TOPK_FRAC)
    fid_ref0=iou(topk_set(sal_ref,TOPK_FRAC),Lref); fid_pq=iou(topk_set(sal_pq,TOPK_FRAC),Lpq)
    log('A1 fidelity IoU(sal,cpa): reference=%.3f  pqm4=%.3f'%(fid_ref0,fid_pq))
    # stability: train K reference models, saliency each, IoU vs CPA and pairwise
    Xtr=np.load(REF+r'\prof_traces.npy').astype(np.float32); a0=np.load(REF+r'\prof_a0.npy').reshape(-1)
    b0=np.load(REF+r'\prof_b0.npy').reshape(-1)
    idx=np.random.default_rng(0).choice(len(Xtr),min(NSUB,len(Xtr)),replace=False)
    Xs=Xtr[idx]; ys=hw_fqmul(a0[idx],b0[idx]).astype(np.int64)
    mu=Xs.mean(0,keepdims=True); sd=Xs.std(0,keepdims=True)+1e-8; Xsn=((Xs-mu)/sd).astype(np.float32)
    sets=[]; fids=[fid_ref0]
    for s in range(K):
        torch.manual_seed(s+1); net=build(); net(torch.zeros(2,1,Xsn.shape[1]))
        opt=torch.optim.Adam(net.parameters(),1e-3); lf=nn.CrossEntropyLoss()
        Xt=torch.tensor(Xsn); Yt=torch.tensor(ys); bs=256
        for _ in range(EP):
            perm=torch.randperm(len(Xsn))
            for i in range(0,len(Xsn)-bs+1,bs):
                j=perm[i:i+bs]; opt.zero_grad(); lf(net(Xt[j].unsqueeze(1)),Yt[j]).backward(); opt.step()
        sal=saliency(net,Xsn); A=topk_set(sal,TOPK_FRAC); sets.append(A)
        f=iou(A,Lref); fids.append(f); log('ref seed %d: fidelity IoU=%.3f'%(s+1,f))
    allsets=[topk_set(sal_ref,TOPK_FRAC)]+sets
    pair=[iou(allsets[i],allsets[j]) for i in range(len(allsets)) for j in range(i+1,len(allsets))]
    res={'topk_frac':TOPK_FRAC,'n_seeds_total':len(allsets),
         'reference':{'fidelity_iou_mean':round(float(np.mean(fids)),3),'fidelity_iou_std':round(float(np.std(fids)),3),
                      'stability_pairwise_iou_mean':round(float(np.mean(pair)),3),
                      'stability_pairwise_iou_std':round(float(np.std(pair)),3),
                      'a1_corr_saliency_cpa':0.500},
         'pqm4':{'fidelity_iou':round(fid_pq,3),'a1_corr_saliency_cpa':0.311,'note':'single A1 model'},
         'interpretation':'High fidelity IoU means the CNN attends to the physically-leaking samples '
            '(CPA region), and high pairwise IoU means this is stable across random initialisations -- '
            'evidence the model exploits real leakage, not a spurious artefact. Complements A1 corr.',
         'minutes':round((time.time()-t0)/60,1)}
    json.dump(res,open(os.path.join(OUT,'A7_lac.json'),'w'),indent=2)
    log('DONE',json.dumps(res['reference'])); print(json.dumps(res,indent=2))
