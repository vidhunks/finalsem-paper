"""A4/C4: Is the pqm4 guessing-entropy plateau an information-theoretic ceiling of the
leakage LABEL, rather than a failure of the network?

We give the attacker a PERFECT (oracle) HW predictor: for each trace it knows the true
Hamming-weight label exactly. We then rank the q secret candidates by likelihood under
this oracle and measure guessing entropy vs. number of traces. If even the oracle plateaus
above rank 1, the ceiling is intrinsic to the HW leakage model (candidate aliasing), not
the CNN. We compare three labels: reference reduced-product HW(fqmul), pqm4 raw-product
HW(hi16) and HW(hi, >>20 byte).
"""
import numpy as np, json, os
Q=3329; RINV=pow(65536,-1,Q)
_HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
D=r'G:\final-paper\data\upload_pqm4b\reference'; OUT=r'G:\final-paper\finalsem-paper\results\A4_identifiability'
os.makedirs(OUT,exist_ok=True)
b=np.load(D+r'\atk_b0.npy').reshape(-1).astype(np.int64)
true=int(np.load(D+r'\atk_a0.npy').reshape(-1)[0]); N=len(b)
cand=np.arange(Q)
def labels(a_vec,b_vec,model):
    a=a_vec.astype(np.int64); bb=b_vec.astype(np.int64)
    if model=='fqmul': return _HW[(a*bb%Q)*RINV%Q]
    p=(a*bb)&0xFFFFFFFF
    if model=='hi16': return _HW[(p>>16)&0xFFFF]
    if model=='hi20': return _HW[(p>>20)&0xFF]
    raise ValueError
def oracle_ge(model, grid, reps=20):
    # predicted label matrix for every candidate over all traces: (Q, N)
    L=labels(np.repeat(cand[:,None],N,1), np.repeat(b[None,:],Q,0), model)
    true_lab=L[true]                                   # oracle = true HW per trace
    # per-trace, per-candidate agreement score with the oracle label (1 if same HW else 0)
    agree=(L==true_lab[None,:]).astype(np.float64)     # (Q,N); log-lik proxy
    agree=np.log(agree*0.999+0.001)                    # smooth so non-matches are penalised
    out={}
    for Nn in grid:
        acc=0.0
        for _ in range(reps):
            idx=np.random.permutation(N)[:Nn]
            s=agree[:,idx].sum(1)
            acc+=int((s>s[true]).sum())+0.5*int((s==s[true]).sum()-1)  # rank, ties shared
        out[Nn]=acc/reps
    return out
grid=[10,25,50,100,200,500,1000,2000,5000,10000,20000]
grid=[g for g in grid if g<=N]
res={}
for model in ['fqmul','hi16','hi20']:
    ge=oracle_ge(model,grid); res[model]=ge
    print('ORACLE %s (true a=%d):'%(model,true))
    for g in grid: print('  %6d -> GE %.1f'%(g,ge[g]))
# count exact structural aliases: candidates whose HW sequence == true over ALL observed b
for model in ['hi16','hi20','fqmul']:
    L=labels(np.repeat(cand[:,None],N,1), np.repeat(b[None,:],Q,0), model)
    alias=int((L==L[true][None,:]).all(1).sum())
    print('model %s: candidates identical to true over all %d b-values = %d (floor GE ~%.1f)'%(model,N,alias,(alias-1)/2))
    res.setdefault('aliases',{})[model]=alias
json.dump({'true_a':true,'n_traces':N,'oracle_ge':{m:{str(k):v for k,v in d.items()} for m,d in res.items() if m!='aliases'},'aliases':res.get('aliases',{}),
           'finding':'If oracle GE plateaus >1, the plateau is an information ceiling of the HW label (candidate aliasing), not the network.'},
          open(os.path.join(OUT,'A4_oracle.json'),'w'),indent=2)
print('saved',os.path.join(OUT,'A4_oracle.json'))
