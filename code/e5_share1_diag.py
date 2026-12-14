import numpy as np
Q=3329; _HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
F=r'G:\final-paper\data\masked_fixed'; V=r'G:\final-paper\data\masked_sub'
def cpa(T,model):
    m=model-model.mean(); Tc=T-T.mean(0)
    r=(Tc*m[:,None]).sum(0)/(np.sqrt((Tc*Tc).sum(0))*np.sqrt((m*m).sum())+1e-9)
    j=int(np.argmax(np.abs(r))); return abs(r[j]),j
def rawhi(a,b,sh=20): p=(a.astype(np.int64)*b.astype(np.int64))&0xFFFFFFFF; return _HW[(p>>sh)&0xFF].astype(float)

N=6000
# ---- 1. VARIABLE-key share1 sanity (should be ~0.57) ----
apV=np.load(V+r'\metadata_ap_0.npy')[:N,0].astype(np.int64)
bs1V=np.load(V+r'\metadata_bp_s1_0.npy')[:N,0].astype(np.int64)
T1V=np.load(V+r'\traces_traces_s1_0.npy',mmap_mode='r')[:N].astype(np.float64)
r,j=cpa(T1V,rawhi(apV,bs1V)); print('[1] VARIABLE-key share1: |r|=%.3f @%d (expect ~0.57)'%(r,j))

# ---- fixed-key load ----
ap=np.load(F+r'\metadata_ap_0.npy')[:N,0].astype(np.int64)
bs1=np.load(F+r'\metadata_bp_s1_0.npy')[:N,0].astype(np.int64)
T1=np.load(F+r'\traces_traces_s1_0.npy',mmap_mode='r')[:N].astype(np.float64)
r,j=cpa(T1,rawhi(ap,bs1)); print('[2] FIXED-key share1 rawhi20: |r|=%.3f @%d'%(r,j))

# ---- 3. row-misalignment test: roll bs1/ap by k rows ----
print('[3] row-shift test (T1 vs rawhi(ap,bs1) with metadata rolled k rows):')
for k in [-3,-2,-1,1,2,3]:
    r,j=cpa(T1, rawhi(np.roll(ap,k), np.roll(bs1,k))); print('     k=%+d -> |r|=%.3f @%d'%(k,r,j))

# ---- 4. alternative leakage models on fixed-key share1 ----
print('[4] alt models on fixed share1:')
for nm,mod in [('HW(bs1)',_HW[bs1&0xFFFF].astype(float)),
               ('HW(ap)',_HW[ap&0xFFFF].astype(float)),
               ('rawhi16',rawhi(ap,bs1,16)),('rawhi24',rawhi(ap,bs1,24)),
               ('HW(fqmul-like a*bs1 modq)',_HW[((ap*bs1)%Q)&0xFFFF].astype(float))]:
    r,j=cpa(T1,mod); print('     %-26s |r|=%.3f @%d'%(nm,r,j))

# ---- 5. desync test: align each trace to mean via xcorr on window, recompute ----
W0,W1=300,700   # window around variable-key-ish POI region
seg=T1[:, :1200]
ref=seg.mean(0)
ref_c=ref-ref.mean()
aligned=np.empty_like(seg); shifts=[]
for i in range(len(seg)):
    s=seg[i]-seg[i].mean()
    cc=np.correlate(s,ref_c,mode='same'); sh=int(np.argmax(cc))-len(ref)//2
    sh=max(-40,min(40,sh)); shifts.append(sh)
    aligned[i]=np.roll(seg[i],-sh)
shifts=np.array(shifts)
r,j=cpa(aligned,rawhi(ap,bs1)); print('[5] desync test: shift std=%.1f samples; after-align |r|=%.3f @%d'%(shifts.std(),r,j))

# ---- 6. does fixed share1 TRACE leak bs0 (swap/label check), and share0 trace strength ----
bs0=np.load(F+r'\metadata_bp_s0_0.npy')[:N,0].astype(np.int64)
T0=np.load(F+r'\traces_traces_s0_0.npy',mmap_mode='r')[:N].astype(np.float64)
r0,j0=cpa(T0,rawhi(ap,bs0)); print('[6] fixed share0 rawhi: |r|=%.3f @%d (strong ref)'%(r0,j0))
r,j=cpa(T1,rawhi(ap,bs0)); print('     fixed share1-trace vs bs0: |r|=%.3f @%d'%(r,j))
