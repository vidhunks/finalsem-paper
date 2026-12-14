import numpy as np
Q=3329; _HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
def rawhi(a,b,sh=20):
    p=(a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF; return (p>>sh)&0xFF
F=r'G:\final-paper\data\masked_fixed'
V=r'G:\final-paper\data\masked_sub'
# ---- fixed-key attack set: verify secret b0 constant ----
ap=np.load(F+r'\metadata_ap_0.npy')[:,0].astype(np.int64)
bs0=np.load(F+r'\metadata_bp_s0_0.npy')[:,0].astype(np.int64)
bs1=np.load(F+r'\metadata_bp_s1_0.npy')[:,0].astype(np.int64)
b=(bs0+bs1)%Q
print('fixed-key b0 unique count:',len(np.unique(b)),'-> true b0 =',int(b[0]) if len(np.unique(b))==1 else 'NOT CONSTANT',' (showing first:',b[:5].tolist(),')')
true=int(b[0])
N=8000
T0=np.load(F+r'\traces_traces_s0_0.npy',mmap_mode='r')[:N].astype(np.float64)
T1=np.load(F+r'\traces_traces_s1_0.npy',mmap_mode='r')[:N].astype(np.float64)
ap=ap[:N]; bs0=bs0[:N]; bs1=bs1[:N]
# POIs: use known share values to locate leak (profiling-style, legit: we have variable-key for that,
# but here just locate on fixed set via the per-trace share HW since shares vary per trace)
def best_poi(T,val):
    hw=_HW[(((ap*val)&0xFFFFFFFF)>>20)&0xFF].astype(float); m=hw-hw.mean(); Tc=T-T.mean(0)
    r=(Tc*m[:,None]).sum(0)/(np.sqrt((Tc*Tc).sum(0))*np.sqrt((m*m).sum())+1e-9)
    return int(np.argmax(np.abs(r))), np.abs(r).max()
p0,c0=best_poi(T0,bs0); p1,c1=best_poi(T1,bs1)
print('POI s0 @%d (corr %.3f), s1 @%d (corr %.3f)'%(p0,c0,p1,c1))
# ---- second-order CPA: combined leakage vs HW(rawhi(a*b_candidate)) ----
L0=T0[:,p0]-T0[:,p0].mean(); L1=T1[:,p1]-T1[:,p1].mean()
comb=L0*L1                                  # centered-product second-order combination
cand=np.arange(Q)
# model per candidate: HW of unmasked product rawhi(a*b)
Mod=_HW[(((np.outer(cand,ap))&0xFFFFFFFF)>>20)&0xFF].astype(np.float64)  # (Q,N)
def ge_curve(grid):
    out={}
    for Nn in grid:
        acc=0.0;R=15
        for _ in range(R):
            idx=np.random.permutation(N)[:Nn]
            c=comb[idx]-comb[idx].mean(); cn=np.sqrt((c*c).sum())+1e-9
            Ms=Mod[:,idx]-Mod[:,idx].mean(1,keepdims=True); mn=np.sqrt((Ms*Ms).sum(1))+1e-9
            score=np.abs((Ms@c)/(mn*cn))
            acc+=(score>score[true]).sum()
        out[Nn]=acc/R
    return out
grid=[50,100,200,500,1000,2000,4000,8000]
GE=ge_curve(grid)
print('2nd-order CPA GE (recover b0=%d):'%true)
for g in grid:
    if g<=N: print('  %5d traces -> GE %.1f'%(g,GE[g]))
