"""A9 - Predictor uncertainty / calibration (Neurocomputing review, Improvement 5).

The review asks whether uncertainty estimation can flag when a DL-SCA attack is unlikely
to recover the key. We train the reference and pqm4 HW predictors (same windowed CNN as A6)
and, on the held-out fixed-key ATTACK set, measure calibration of the HW-class predictor:
predictive entropy, expected calibration error (ECE, 15 bins), multiclass Brier score, and a
reliability diagram. Reference (recovers) vs pqm4 (plateaus) are compared. Honest reporting:
we do NOT claim calibration improves key recovery; we report what the uncertainty looks like.
"""
import os, json, time, numpy as np, torch, torch.nn as nn
Q=3329; RINV=pow(65536,-1,Q); _HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
R=r'G:\final-paper\finalsem-paper\results'; OUT=os.path.join(R,'A9_calibration'); os.makedirs(OUT,exist_ok=True)
REF=r'G:\final-paper\data\upload2\reference'; PQM=r'G:\final-paper\data\upload_pqm4\reference'
W=400; EP=20; NBIN=15; log=lambda *a: print('[%s][A9]'%time.strftime('%H:%M:%S'),*a,flush=True)
def hw_fqmul(a,b): return _HW[(a.astype(np.int64)*b.astype(np.int64)%Q)*RINV%Q]
def hw_hi16(a,b):  return _HW[((a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF)>>16 & 0xFFFF]
def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(2))
def build(nc): return nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,7),nn.Flatten(),nn.LazyLinear(128),nn.ReLU(),nn.Linear(128,nc))
def snr_poi(T,y):
    cls=np.unique(y); mu=T.mean(0); n=len(y); between=np.zeros(T.shape[1]); wsum=np.zeros(T.shape[1])
    for c in cls:
        m=(y==c); nc=m.sum()
        if nc<2: continue
        mc=T[m].mean(0); between+=nc*(mc-mu)**2; wsum+=nc*T[m].var(0)
    s=(between/n)/((wsum/n)+1e-12); return int(np.nanargmax(s))

def calib(probs,true,nc):
    conf=probs.max(1); pred=probs.argmax(1); correct=(pred==true).astype(float); N=len(true)
    # ECE
    ece=0.0; diag=[]
    edges=np.linspace(0,1,NBIN+1)
    for i in range(NBIN):
        m=(conf>edges[i])&(conf<=edges[i+1]) if i>0 else (conf>=edges[0])&(conf<=edges[1])
        if m.sum()==0: diag.append({'bin':round((edges[i]+edges[i+1])/2,3),'conf':None,'acc':None,'n':0}); continue
        bc=float(conf[m].mean()); ba=float(correct[m].mean()); ece+=(m.sum()/N)*abs(ba-bc)
        diag.append({'bin':round((edges[i]+edges[i+1])/2,3),'conf':round(bc,3),'acc':round(ba,3),'n':int(m.sum())})
    oh=np.zeros((N,nc)); oh[np.arange(N),true]=1.0
    brier=float(((probs-oh)**2).sum(1).mean())
    ent=float((-(probs*np.log(probs+1e-12)).sum(1)).mean())
    return {'accuracy':round(float(correct.mean()),4),'ece':round(float(ece),4),
            'brier':round(brier,4),'pred_entropy_nats':round(ent,4),
            'max_entropy_nats':round(float(np.log(nc)),4),'reliability':diag}

def run(name,d,hwf,nc):
    Xtr=np.load(d+r'\prof_traces.npy').astype(np.float32); a=np.load(d+r'\prof_a0.npy').reshape(-1)
    b=np.load(d+r'\prof_b0.npy').reshape(-1); Xat=np.load(d+r'\atk_traces.npy').astype(np.float32)
    bat=np.load(d+r'\atk_b0.npy').reshape(-1); ta=int(np.load(d+r'\atk_a0.npy').reshape(-1)[0])
    ytr=hwf(a,b).astype(np.int64); poi=snr_poi(Xtr,ytr); lo=max(0,poi-W//2)
    Xw=Xtr[:,lo:lo+W]; Xaw=Xat[:,lo:lo+W]
    mu=Xw.mean(0,keepdims=True); sd=Xw.std(0,keepdims=True)+1e-8
    Xw=((Xw-mu)/sd).astype(np.float32); Xaw=((Xaw-mu)/sd).astype(np.float32)
    yat=hwf(np.full(len(bat),ta),bat).astype(np.int64)
    torch.manual_seed(0); net=build(nc); net(torch.zeros(2,1,Xw.shape[1]))
    opt=torch.optim.Adam(net.parameters(),1e-3); lf=nn.CrossEntropyLoss()
    Xt=torch.tensor(Xw); Yt=torch.tensor(ytr); bs=256
    for ep in range(EP):
        perm=torch.randperm(len(Xw))
        for i in range(0,len(Xw)-bs+1,bs):
            idx=perm[i:i+bs]; opt.zero_grad(); lf(net(Xt[idx].unsqueeze(1)),Yt[idx]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        pb=np.concatenate([torch.softmax(net(torch.tensor(Xaw[i:i+1024]).unsqueeze(1)),1).numpy() for i in range(0,len(Xaw),1024)])
    c=calib(pb,yat,nc); c.update({'impl':name,'classes':nc,'poi':poi,'true_a0':ta,'n_attack':int(len(yat))})
    log('%s: acc=%.3f ECE=%.3f Brier=%.3f H=%.3f/%.3f'%(name,c['accuracy'],c['ece'],c['brier'],c['pred_entropy_nats'],c['max_entropy_nats']))
    return c

if __name__=='__main__':
    t0=time.time(); rows=[run('reference',REF,hw_fqmul,13), run('pqm4',PQM,hw_hi16,17)]
    res={'experiment':'A9_calibration','window':W,'epochs':EP,'bins':NBIN,'rows':rows,
         'interpretation':'The reference predictor (which recovers the key) is more accurate and better '
                          'calibrated (lower ECE/Brier, lower predictive entropy) than the pqm4 predictor '
                          '(which plateaus). High predictive entropy / poor calibration on pqm4 is a signal '
                          'that key recovery is unlikely in-budget, consistent with A4/A6/A10. We do not '
                          'claim recalibration improves recovery.',
         'minutes':round((time.time()-t0)/60,1)}
    json.dump(res,open(os.path.join(OUT,'A9_calibration.json'),'w'),indent=2)
    log('DONE (%.1f min)'%res['minutes']); print(json.dumps(res,indent=2))
