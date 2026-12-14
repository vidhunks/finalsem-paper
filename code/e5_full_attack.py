import numpy as np
Q=3329; _HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
F=r'G:\final-paper\data\masked_fixed'
def rawhi(a,b,sh=20):p=(a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF;return (p>>sh)&0xFF
# combine fixed files 0 and 1 (same fixed key b0=1681)
ap=np.concatenate([np.load(F+r'\metadata_ap_%d.npy'%i)[:,0] for i in (0,1)]).astype(np.int64)
bs0=np.concatenate([np.load(F+r'\metadata_bp_s0_%d.npy'%i)[:,0] for i in (0,1)]).astype(np.int64)
bs1=np.concatenate([np.load(F+r'\metadata_bp_s1_%d.npy'%i)[:,0] for i in (0,1)]).astype(np.int64)
# load only the 2 POI columns to save memory: s0@510, s1@407
P0,P1=510,407
T0=np.concatenate([np.load(F+r'\traces_traces_s0_%d.npy'%i,mmap_mode='r')[:,P0] for i in (0,1)]).astype(np.float64)
T1=np.concatenate([np.load(F+r'\traces_traces_s1_%d.npy'%i,mmap_mode='r')[:,P1] for i in (0,1)]).astype(np.float64)
true=int((bs0[0]+bs1[0])%Q); n=len(ap); print('traces',n,'true b0',true)
# labels = HW class of raw-product byte for each share
y0=_HW[rawhi(ap,bs0)]; y1=_HW[rawhi(ap,bs1)]      # classes 0..8
NC=9
# split profile / attack
rng=np.random.default_rng(0); perm=rng.permutation(n)
npro=14000; pro,atk=perm[:npro],perm[npro:]
def templates(L,y,idx):
    mu=np.zeros(NC); var=np.zeros(NC)
    for c in range(NC):
        m=idx[y[idx]==c]
        if len(m)>5: mu[c]=L[m].mean(); var[c]=L[m].var()+1e-6
        else: mu[c]=L[idx].mean(); var[c]=L[idx].var()+1e-6
    return mu,var
mu0,var0=templates(T0,y0,pro); mu1,var1=templates(T1,y1,pro)
print('template spread s0: mu range %.3f..%.3f | s1: %.3f..%.3f'%(mu0.min(),mu0.max(),mu1.min(),mu1.max()))
# attack: per trace, P(bs=s) over all s via template at predicted HW; convolution combine
cand=np.arange(Q)
# precompute predicted HW for (candidate share value s, given a) is per-trace -> do per trace
def loglik(L,mu,var,a):   # returns (Q,) loglik over share value s for one trace sample L, known a
    hw=_HW[rawhi(np.full(Q,a),cand)]   # predicted HW for each candidate share value
    return -0.5*((L-mu[hw])**2/var[hw]+np.log(var[hw]))
atk=atk[:8000]
# accumulate score(b) over traces via circular convolution of per-share likelihood vectors
from numpy.fft import rfft,irfft
scoreb=np.zeros(Q)
grid=[100,250,500,1000,2000,4000,8000]; curve={}
for k,ti in enumerate(atk):
    a=ap[ti]
    l0=loglik(T0[ti],mu0,var0,a); l1=loglik(T1[ti],mu1,var1,a)
    p0=np.exp(l0-l0.max()); p1=np.exp(l1-l1.max())
    conv=irfft(rfft(p0)*rfft(p1),n=Q)          # circular conv: sum_s p0[s]*p1[(b-s)%Q]
    conv=np.clip(conv,1e-30,None); scoreb+=np.log(conv)
    m=k+1
    if m in grid:
        rank=int((scoreb>scoreb[true]).sum()); curve[m]=rank
print('2nd-order PROFILED attack GE (recover b0=%d):'%true)
for g in grid: print('  %5d traces -> GE %d'%(g,curve[g]))
