"""E5 decisive test: profiled DEEP-LEARNING second-order attack on masked mkm4.
Train a CNN per share on the fixed-key masked traces to predict the HW class of that
share's raw-product byte, then combine the two networks' soft outputs over the mask
(circular convolution) to recover the secret coefficient b0. Compares each CNN's class
accuracy to the majority-class baseline and reports the attack guessing-entropy curve.

Decides the E5 paper branch:
  - attack GE converges            -> DL breaks the mask where classical 2nd-order CPA fails (headline)
  - CNN_s1 ~ baseline, GE flat      -> fixed-key share-1 is data-limited (documented limitation)

CPU-friendly: crops a window covering both share POIs. Run after E2d frees the CPU.
"""
import os, time, numpy as np, torch, torch.nn as nn
Q=3329; _HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
F=r'G:\final-paper\data\masked_fixed'; OUT=r'G:\final-paper\finalsem-paper\results\E5_masked'
os.makedirs(OUT,exist_ok=True)
WIN=(0,2048); NC=9; dev='cpu'
torch.manual_seed(0); np.random.seed(0)
def log(*a): print('[%s][E5cnn]'%time.strftime('%H:%M:%S'),*a,flush=True)
def rawhi(a,b,sh=20): p=(a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF; return (p>>sh)&0xFF

def load(share):
    ap=np.concatenate([np.load(F+r'\metadata_ap_%d.npy'%i)[:,0] for i in (0,1)]).astype(np.int64)
    bs=np.concatenate([np.load(F+r'\metadata_bp_s%d_%d.npy'%(share,i))[:,0] for i in (0,1)]).astype(np.int64)
    X=np.concatenate([np.load(F+r'\traces_traces_s%d_%d.npy'%(share,i),mmap_mode='r')[:,WIN[0]:WIN[1]] for i in (0,1)]).astype(np.float32)
    return ap,bs,X

def build():
    def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(4))
    return nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,11),blk(64,64,11),
                         nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,NC))

def train_share(share,epochs=30):
    ap,bs,X=load(share); n=len(bs); y=_HW[rawhi(ap,bs)]
    mu=X[:14000].mean(0,keepdims=True); sd=X[:14000].std(0,keepdims=True)+1e-6; Xs=(X-mu)/sd
    tr=np.arange(14000); te=np.arange(14000,n)
    base=np.bincount(y[te],minlength=NC).max()/len(te)
    m=build().to(dev); opt=torch.optim.Adam(m.parameters(),1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(Xs[tr]); yt=torch.tensor(y[tr]); bs_=256
    for ep in range(epochs):
        m.train(); perm=torch.randperm(len(tr))
        for i in range(0,len(tr),bs_):
            idx=perm[i:i+bs_]; opt.zero_grad()
            loss=lf(m(Xt[idx].unsqueeze(1)),yt[idx]); loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        pr=[]
        for i in range(0,len(te),512):
            pr.append(torch.softmax(m(torch.tensor(Xs[te][i:i+512]).unsqueeze(1)),1).numpy())
        P=np.concatenate(pr)
    acc=(P.argmax(1)==y[te]).mean()
    log('share%d: CNN class-acc %.3f (majority baseline %.3f)'%(share,acc,base))
    return ap[te],bs[te],P,base,acc

def attack(ap0,bs0,P0,ap1,bs1,P1):
    true=int((bs0[0]+bs1[0])%Q); n=len(ap0)
    cand=np.arange(Q)
    from numpy.fft import rfft,irfft
    score=np.zeros(Q); grid=[100,250,500,1000,2000,4000,6000]; curve={}
    order=np.random.permutation(n)
    for k,ti in enumerate(order):
        a=ap0[ti]
        hw=_HW[rawhi(np.full(Q,a),cand)]        # predicted HW per candidate share value
        p0=P0[ti][hw]; p1=P1[ti][hw]
        p0=np.clip(p0,1e-9,None); p1=np.clip(p1,1e-9,None)
        conv=np.clip(irfft(rfft(p0)*rfft(p1),n=Q),1e-30,None)
        score+=np.log(conv); m=k+1
        if m in grid: curve[m]=int((score>score[true]).sum())
    return true,curve

if __name__=='__main__':
    t0=time.time()
    ap0,bs0,P0,b0,a0=train_share(0); ap1,bs1,P1,b1,a1=train_share(1)
    true,curve=attack(ap0,bs0,P0,ap1,bs1,P1)
    log('DL 2nd-order attack GE (recover b0=%d):'%true)
    for g in sorted(curve): log('  %5d traces -> GE %d'%(g,curve[g]))
    import json
    json.dump({'experiment':'E5_cnn_second_order','true_b0':true,
               'cnn_share0_acc':float(a0),'cnn_share0_baseline':float(b0),
               'cnn_share1_acc':float(a1),'cnn_share1_baseline':float(b1),
               'attack_GE':{str(k):v for k,v in curve.items()},
               'verdict':'converges=DL-breaks-mask; flat=data-limited'},
              open(os.path.join(OUT,'E5_cnn_result.json'),'w'),indent=2)
    log('done in %.1f min -> saved E5_cnn_result.json'%((time.time()-t0)/60))
