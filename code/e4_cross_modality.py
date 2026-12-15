"""E4: cross-modality (EM vs power) leakage-model test on the Kyber reference pair-pointwise
multiplication. We attacked this operation by EM (our main dataset); here we attack the SAME
operation captured by POWER (Rezaeezade et al., Zenodo 15352482). The question (cross-modality
C1/C2): does the same leaking intermediate / portable raw-product label hold across acquisition
modalities? We (1) characterise which label leaks on power (reduced fqmul vs raw product vs
operand vs output), (2) locate the POI, (3) train a CNN and report honest statistics (GE at full
traces + TTD). Runs on Colab (pulls the public Zenodo zip) or locally if the zip is present.

Colab: !pip -q install scipy torch numpy && python e4_cross_modality.py
"""
import os, io, time, zipfile, glob, json, urllib.request, numpy as np
Q=3329; RINV=pow(65536,-1,Q)
_HW8=np.array([bin(i).count('1') for i in range(256)],np.int64)
_HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
ZURL="https://zenodo.org/api/records/15352482/files/Reference-PPM.zip/content"
HERE=os.path.dirname(os.path.abspath(__file__)) if '__file__' in dir() else '.'
# look for the zip locally first (repo data dir), else download next to this script
CANDS=[r'G:\final-paper\data\ppm_power\Reference-PPM.zip','Reference-PPM.zip','/content/Reference-PPM.zip']
OUT=os.path.join(HERE,'..','results','E4_crossmodality'); os.makedirs(OUT,exist_ok=True)
log=lambda *a: print('[%s][E4]'%time.strftime('%H:%M:%S'),*a,flush=True)

def get_zip():
    for c in CANDS:
        if os.path.exists(c) and os.path.getsize(c)>1e9:
            try: zipfile.ZipFile(c).testzip(); return c
            except Exception: pass
    dst='Reference-PPM.zip'; log('downloading power dataset from Zenodo ...')
    urllib.request.urlretrieve(ZURL,dst); return dst

def load(zpath, n_traces, want_feats=True):
    import scipy.io as sio
    z=zipfile.ZipFile(zpath); names=z.namelist()
    tfiles=sorted([n for n in names if 'tracesA' in n and n.endswith('.mat')],
                  key=lambda s:int(''.join(filter(str.isdigit,s.split('tracesA')[1]))))
    nfiles=sorted([n for n in names if 'noncesA' in n and n.endswith('.mat')],
                  key=lambda s:int(''.join(filter(str.isdigit,s.split('noncesA')[1]))))
    T=[]; V=[]; got=0
    for tf,nf in zip(tfiles,nfiles):
        with z.open(tf) as f: tr=sio.loadmat(io.BytesIO(f.read()),squeeze_me=True)['tracesA']
        with z.open(nf) as f: vv=sio.loadmat(io.BytesIO(f.read()),squeeze_me=True)['noncesA']
        tr=np.atleast_2d(np.array(tr,dtype=np.float32)); vv=np.atleast_2d(np.array(vv,dtype=np.int64))
        T.append(tr if want_feats else None); V.append(vv); got+=len(tr)
        if got>=n_traces: break
    V=np.concatenate(V)[:n_traces]
    T=np.concatenate(T)[:n_traces] if want_feats else None
    return T,V

def cpa(Tsc,tn,labelvec):
    m=labelvec.astype(float); m=m-m.mean()
    return np.abs(Tsc.T.dot(m))/(tn*np.sqrt((m*m).sum())+1e-9)

if __name__=='__main__':
    t0=time.time(); zpath=get_zip(); log('zip',zpath,'%.2f GB'%(os.path.getsize(zpath)/1e9))
    # ---- pass 1: leakage characterisation on a small subset ----
    T,V=load(zpath, 15000); S=T.shape[1]; log('loaded',T.shape,'nonces',V.shape)
    Tsc=T[:3000]-T[:3000].mean(0,keepdims=True); tn=np.sqrt((Tsc*Tsc).sum(0))+1e-9  # CPA on first 3000
    # operands: 2 bytes each -> 16-bit coefficient (mod q). cols: [0,1]=key a, [2,3]=input b, [4,5]=output
    a=(V[:,0]|(V[:,1]<<8))%Q; b=(V[:,2]|(V[:,3]<<8))%Q
    out=(V[:,4]|(V[:,5]<<8))
    red=_HW[(a*b%Q)*RINV%Q]                      # reduced (Montgomery) product HW
    raw=_HW[((a*b)&0xFFFFFFFF)>>16 & 0xFFFF]      # raw 32-bit product, high half HW
    opb=_HW[b]; opa=_HW[a]; outhw=_HW[out&0xFFFF]
    cand_labels={'reduced_fqmul':red,'raw_hi16':raw,'operand_b':opb,'operand_a(secret)':opa,'output':outhw}
    chars={}
    for nm,lv in cand_labels.items():
        r=cpa(Tsc,tn,lv[:3000]); chars[nm]={'max_cpa':round(float(r.max()),3),'poi':int(np.argmax(r))}
        log('label %-18s max|CPA| %.3f @ POI %d'%(nm,r.max(),int(np.argmax(r))))
    # choose the secret-dependent attack label: prefer reduced if it leaks, else raw
    atk='reduced_fqmul' if chars['reduced_fqmul']['max_cpa']>=chars['raw_hi16']['max_cpa'] else 'raw_hi16'
    poi=chars[atk]['poi']; log('ATTACK label=%s POI=%d'%(atk,poi))
    # ---- pass 2: CNN attack, cropped window around POI ----
    import torch, torch.nn as nn
    W=400; lo=max(0,poi-W//2); hi=lo+W
    Tp=T[:, lo:hi];
    def lab(aa,bb):
        p=aa.astype(np.int64)*bb.astype(np.int64)
        return _HW[(p%Q)*RINV%Q] if atk=='reduced_fqmul' else _HW[((p)&0xFFFFFFFF)>>16 & 0xFFFF]
    NC=17  # full HW range of a 16-bit intermediate (covers reduced 0..12 and raw-hi16); attack
           # candidates span more classes than the fixed-key training labels, so fix the width
    # profiling: this subset's traces (variable a,b). Attack: hold out a fixed-a subset by resampling.
    # Here a,b both vary; we do a standard profiled attack: train on 2400, attack on 600 using known b.
    ntr=11000; mu=Tp[:ntr].mean(0,keepdims=True); sd=Tp[:ntr].std(0,keepdims=True)+1e-8
    Xtr=((Tp[:ntr]-mu)/sd).astype(np.float32); Ytr=lab(a[:ntr],b[:ntr]).astype(np.int64)
    Xat=((Tp[ntr:]-mu)/sd).astype(np.float32); aat=a[ntr:]; bat=b[ntr:]
    def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(2))
    dev='cuda' if torch.cuda.is_available() else 'cpu'
    net=nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,7),nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,NC)).to(dev)
    net(torch.zeros(2,1,W).to(dev))
    opt=torch.optim.Adam(net.parameters(),1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(Xtr); Yt=torch.tensor(Ytr); bs=128
    for ep in range(25):
        perm=torch.randperm(len(Xtr))
        for i in range(0,len(Xtr),bs):
            idx=perm[i:i+bs]; opt.zero_grad(); lf(net(Xt[idx].unsqueeze(1).to(dev)),Yt[idx].to(dev)).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        lp=np.concatenate([torch.log_softmax(net(torch.tensor(Xat[i:i+512]).unsqueeze(1).to(dev)),1).cpu().numpy() for i in range(0,len(Xat),512)])
    # guessing entropy for the SECRET a (fixed-key style: fix true a = most common, attack with known b)
    truea=int(np.bincount(aat).argmax()); Na=len(Xat); cand=np.arange(Q)
    pm=lab(np.repeat(cand[:,None],Na,1),np.repeat(bat[None,:],Q,0))
    contrib=lp[np.arange(Na)[None,:],pm]; accs=[]
    for _ in range(20):
        pr=np.random.permutation(Na); cum=np.cumsum(contrib[:,pr],1); accs.append((cum>cum[truea][None,:]).sum(0))
    g=np.mean(accs,0); ttd=-1
    for idx in np.where(g<=0.5)[0]:
        if (g[idx:]<=0.5).all(): ttd=int(idx)+1; break
    res={'modality':'power','operation':'reference pair-pointwise multiplication',
         'leakage_characterization':chars,'attack_label':atk,'poi':poi,'classes':NC,
         'true_a':truea,'n_profile':ntr,'n_attack':Na,'ge_final':round(float(g[-1]),2),'ttd':ttd,'device':dev,
         'cross_modality_note':'EM reference leaks the reduced (Montgomery) product at CPA 0.41; '
            'this run reports which intermediate leaks on POWER for the same operation.',
         'minutes':round((time.time()-t0)/60,1)}
    json.dump(res,open(os.path.join(OUT,'E4_crossmodality.json'),'w'),indent=2)
    log('DONE label=%s GE_final=%.2f TTD=%s (%.1f min)'%(atk,g[-1],ttd,res['minutes']))
    print(json.dumps(res,indent=2))
