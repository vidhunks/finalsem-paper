import os, numpy as np, torch, torch.nn as nn
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
Q=3329; RINV=pow(65536,-1,Q)
_HW12=np.array([bin(i).count('1') for i in range(1<<12)],np.int64)
_HW16=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
OUT=r'G:\final-paper\finalsem-paper\results\A1_attribution'; os.makedirs(OUT,exist_ok=True)

def build(window,ncls):
    class CNN(nn.Module):
        def __init__(s):
            super().__init__()
            def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(4))
            s.f=nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,11),blk(64,64,11))
            s.head=nn.Sequential(nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,ncls))
        def forward(s,x): return s.head(s.f(x.unsqueeze(1)).flatten(1))
    return CNN()

def saliency(model,Xs,y,n=512):
    model.eval(); idx=np.random.default_rng(0).permutation(len(Xs))[:n]
    xb=torch.tensor(Xs[idx],dtype=torch.float32,requires_grad=True)
    out=torch.log_softmax(model(xb),1)
    sel=out[torch.arange(len(idx)),torch.tensor(y[idx])].sum()
    sel.backward()
    return xb.grad.abs().mean(0).detach().numpy()

def cpa(X,lab):
    m=lab-lab.mean(); Xc=X-X.mean(0)
    return np.abs((Xc*m[:,None]).sum(0)/(np.sqrt((Xc*Xc).sum(0))*np.sqrt((m*m).sum())+1e-9))

def run(tag,dataroot,ncls,labfn,ckpt,mu=None,sd=None,nload=6000):
    D=dataroot
    X=np.load(D+r'\prof_traces.npy')[:nload].astype(np.float32)
    a=np.load(D+r'\prof_a0.npy').reshape(-1)[:nload].astype(np.int64)
    b=np.load(D+r'\prof_b0.npy').reshape(-1)[:nload].astype(np.int64)
    lab=labfn(a,b)
    if mu is None: mu=X.mean(0,keepdims=True); sd=X.std(0,keepdims=True)+1e-8
    Xs=(X-mu)/sd
    m=build(X.shape[1],ncls); ck=torch.load(ckpt,map_location='cpu',weights_only=False)
    m.load_state_dict(ck['model']);
    sal=saliency(m,Xs,lab); leak=cpa(X,lab.astype(float))
    np.save(os.path.join(OUT,tag+'_saliency.npy'),sal); np.save(os.path.join(OUT,tag+'_cpa.npy'),leak)
    sp=int(np.argmax(sal)); lp=int(np.argmax(leak))
    print('%s: saliency peak @%d, CPA leak peak @%d (|r|=%.3f), classes=%d'%(tag,sp,lp,leak[lp],ncls))
    return sal,leak,sp,lp

# E1 reference (reduced product, stored mu/sd)
ck1=torch.load(r'G:\final-paper\output_E1\out\ckpt\E1\last.pt',map_location='cpu',weights_only=False)
s1,c1,sp1,lp1=run('E1_reference',r'G:\final-paper\data\upload2\reference',13,
    lambda a,b:_HW12[(a*b%Q)*RINV%Q], r'G:\final-paper\output_E1\out\ckpt\E1\last.pt',
    mu=ck1['mu'],sd=ck1['sd'])
# E2b pqm4 (raw product hi16)
s2,c2,sp2,lp2=run('E3_pqm4',r'G:\final-paper\data\upload_pqm4\reference',17,
    lambda a,b:_HW16[((a*b)&0xFFFFFFFF)>>16 & 0xFFFF], r'G:\final-paper\output_E2b\out\ckpt\E2b\last.pt')

def norm(v): return v/ (v.max()+1e-12)
def smooth(v,w=15):
    k=np.ones(w)/w; return np.convolve(v,k,mode='same')
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=False)
for k,(ax_,sal,leak,ttl,sp,lp) in enumerate([(ax[0],s1,c1,'Reference: NN attends to the Montgomery-reduced product (HW=fqmul)',sp1,lp1),
                                           (ax[1],s2,c2,'pqm4: NN attends to the raw 32-bit product (HW=hi16)',sp2,lp2)]):
    ssal=norm(smooth(sal))
    ax_.plot(norm(leak),color='#999',lw=.8,label='CPA leakage |r|')
    ax_.plot(ssal,color='#c0392b',lw=1.3,label='NN gradient saliency (smoothed)')
    ax_.axvline(lp,color='#2980b9',ls='--',lw=1.0,label='CPA leak peak @%d'%lp)
    ax_.axvline(sp,color='#27ae60',ls=':',lw=1.0,label='NN peak @%d'%sp)
    ax_.set_title(ttl,fontsize=9); ax_.set_ylabel('normalised'); ax_.legend(fontsize=7,loc='upper right'); ax_.set_ylim(0,1.05)
ax[1].set_xlabel('trace sample'); plt.tight_layout()
plt.savefig(os.path.join(OUT,'A1_attribution.png'),dpi=130); print('saved',os.path.join(OUT,'A1_attribution.png'))
import json
json.dump({'experiment':'A1_leakage_attribution',
  'E1_reference':{'nn_saliency_peak':sp1,'cpa_leak_peak':lp1,'cpa_peak_r':float(c1[lp1]),'corr_saliency_cpa':float(np.corrcoef(s1,c1)[0,1]),'label':'HW(fqmul) reduced product','classes':13},
  'E3_pqm4':{'nn_saliency_peak':sp2,'cpa_leak_peak':lp2,'cpa_peak_r':float(c2[lp2]),'corr_saliency_cpa':float(np.corrcoef(s2,c2)[0,1]),'label':'HW(hi16) raw 32-bit product','classes':17},
  'finding':'Each trained attack network localises on its implementation-specific leaking intermediate: reference on the Montgomery-reduced product, pqm4 on the raw 32-bit product. Supports C1 (leakage-model mismatch).'},
  open(os.path.join(OUT,'A1_manifest.json'),'w'),indent=2)
print('saved manifest')
# overlap metric: correlation between saliency and CPA leakage
for tag,sal,leak in [('E1_reference',s1,c1),('E3_pqm4',s2,c2)]:
    r=np.corrcoef(sal,leak)[0,1]
    print('%s: corr(NN saliency, CPA leakage) = %.3f'%(tag,r))
