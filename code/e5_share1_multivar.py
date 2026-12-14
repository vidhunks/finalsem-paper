import numpy as np
Q=3329; _HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
F=r'G:\final-paper\data\masked_fixed'
def rawhi(a,b,sh=20):p=(a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF;return (p>>sh)&0xFF
NC=9
def extract_test(share,P_guess,tag):
    ap=np.concatenate([np.load(F+r'\metadata_ap_%d.npy'%i)[:,0] for i in (0,1)]).astype(np.int64)
    bs=np.concatenate([np.load(F+r'\metadata_bp_s%d_%d.npy'%(share,i))[:,0] for i in (0,1)]).astype(np.int64)
    X=np.concatenate([np.load(F+r'\traces_traces_s%d_%d.npy'%(share,i),mmap_mode='r')[:] for i in (0,1)]).astype(np.float32)
    y=_HW[rawhi(ap,bs)]; n=len(y)
    tr=np.arange(14000); te=np.arange(14000,n)
    # select top-K POIs by correlation with y on train
    yc=y[tr]-y[tr].mean(); Xc=X[tr]-X[tr].mean(0)
    corr=np.abs((Xc*yc[:,None]).sum(0))/(np.sqrt((Xc*Xc).sum(0))*np.sqrt((yc*yc).sum())+1e-9)
    for K in (1,10,50,200):
        poi=np.argsort(corr)[-K:]
        Xtr=X[tr][:,poi]; Xte=X[te][:,poi]
        mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Xtr=(Xtr-mu)/sd; Xte=(Xte-mu)/sd
        # pooled-covariance LDA templates over NC classes
        cmean=np.zeros((NC,K))
        for c in range(NC):
            m=Xtr[y[tr]==c]
            cmean[c]=m.mean(0) if len(m)>5 else Xtr.mean(0)
        cov=np.cov(Xtr.T)+1e-3*np.eye(K); inv=np.linalg.pinv(cov)
        # classify test by nearest Mahalanobis mean
        d=((Xte[:,None,:]-cmean[None])@inv*(Xte[:,None,:]-cmean[None])).sum(-1)
        pred=d.argmin(1); acc=(pred==y[te]).mean()
        print('  %s K=%3d: class-acc %.3f (chance %.3f, maxcorr %.3f)'%(tag,K,acc,1/NC,corr[poi].max()))
print('share0 (strong ref):'); extract_test(0,510,'s0')
print('share1 (weak?):');      extract_test(1,407,'s1')
