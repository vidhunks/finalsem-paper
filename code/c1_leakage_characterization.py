"""C1: cross-implementation leakage characterization / leakage-model auto-detector.
For each implementation and each candidate leakage intermediate, report the maximum |CPA|
correlation over the trace. The argmax per implementation identifies which intermediate it
leaks -- reference: Montgomery-reduced product; pqm4 & masked shares: raw 32-bit product.
A reference-trained model's intermediate is near-blind on pqm4, which is why transfer fails.
"""
import numpy as np, json, os
Q=3329; RINV=pow(65536,-1,Q)
_HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
OUT=r'G:\final-paper\finalsem-paper\results\C1_leakage'; os.makedirs(OUT,exist_ok=True)
def maxcpa(T,model):
    m=model-model.mean(); Tc=T-T.mean(0)
    r=(Tc*m[:,None]).sum(0)/(np.sqrt((Tc*Tc).sum(0))*np.sqrt((m*m).sum())+1e-9)
    return float(np.abs(r).max())
def models(a,b):
    a=a.astype(np.int64); b=b.astype(np.int64); p=(a*b)&0xFFFFFFFF
    return {
      'reduced_fqmul_HW': _HW[(a*b%Q)*RINV%Q].astype(float),
      'raw_hi16_HW':      _HW[(p>>16)&0xFFFF].astype(float),
      'raw_hi20_byte_HW': _HW[(p>>20)&0xFF].astype(float),
      'operand_b_HW':     _HW[b&0xFFFF].astype(float),
    }
def run(tag, Tpath, apath, bpath, N=6000, col=0):
    a=np.load(apath)[:N]; a=a[:,col] if a.ndim>1 else a.reshape(-1)[:N]
    b=np.load(bpath)[:N]; b=b[:,col] if b.ndim>1 else b.reshape(-1)[:N]
    T=np.load(Tpath,mmap_mode='r')[:N].astype(np.float64)
    if T.shape[1]>6000: T=T[:, :6000]     # cap width for speed
    row={k:round(maxcpa(T,m),3) for k,m in models(a.astype(np.int64),b.astype(np.int64)).items()}
    # key-recovery intermediates depend on the SECRET a; operand_b_HW is a secret-independent baseline
    secret_dep={k:v for k,v in row.items() if k!='operand_b_HW'}
    best=max(secret_dep,key=secret_dep.get)
    print('%-16s: '%tag + ' '.join('%s=%.3f'%(k,v) for k,v in row.items()) + '  -> leaks(secret-dep): %s'%best)
    return row,best

R=r'G:\final-paper\data'
table={}
# reference (prof set: prof_a0/prof_b0)
table['reference'],_=run('reference', R+r'\upload2\reference\prof_traces.npy', R+r'\upload2\reference\prof_a0.npy', R+r'\upload2\reference\prof_b0.npy')
# pqm4
table['pqm4'],_=run('pqm4', R+r'\upload_pqm4b\reference\prof_traces.npy', R+r'\upload_pqm4b\reference\prof_a0.npy', R+r'\upload_pqm4b\reference\prof_b0.npy')
# masked share0 / share1 (variable-key profiling: ap, bp_s0/bp_s1)
table['masked_share0'],_=run('masked_share0', R+r'\masked_sub\traces_traces_s0_0.npy', R+r'\masked_sub\metadata_ap_0.npy', R+r'\masked_sub\metadata_bp_s0_0.npy')
table['masked_share1'],_=run('masked_share1', R+r'\masked_sub\traces_traces_s1_0.npy', R+r'\masked_sub\metadata_ap_0.npy', R+r'\masked_sub\metadata_bp_s1_0.npy')
json.dump(table, open(os.path.join(OUT,'C1_leakage_table.json'),'w'), indent=2)
print('saved', os.path.join(OUT,'C1_leakage_table.json'))

# heatmap
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    impls=list(table); cols=list(next(iter(table.values())))
    M=np.array([[table[i][c] for c in cols] for i in impls])
    fig,ax=plt.subplots(figsize=(7,3.2)); im=ax.imshow(M,cmap='viridis',vmin=0,vmax=0.75,aspect='auto')
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols,rotation=20,ha='right',fontsize=8)
    ax.set_yticks(range(len(impls))); ax.set_yticklabels(impls,fontsize=9)
    for i in range(len(impls)):
        for j in range(len(cols)): ax.text(j,i,'%.2f'%M[i,j],ha='center',va='center',color='w',fontsize=8)
    ax.set_title('Max |CPA| per implementation x leakage intermediate',fontsize=9)
    plt.colorbar(im,fraction=0.046); plt.tight_layout()
    plt.savefig(os.path.join(OUT,'C1_leakage_heatmap.png'),dpi=130); print('saved heatmap')
except Exception as e: print('plot skipped:',e)
