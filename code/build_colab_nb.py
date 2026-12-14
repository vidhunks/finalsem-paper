import json
def code(src): return {"cell_type":"code","metadata":{},"execution_count":None,"outputs":[],"source":src.splitlines(keepends=True)}
def md(src): return {"cell_type":"markdown","metadata":{},"source":src.splitlines(keepends=True)}
cells=[]
cells.append(md(
"""# ML-KEM DL-SCA - Colab GPU runner (Kaggle-sourced)

Runs the ML-KEM side-channel experiments on **Colab's free GPU**, pulling the trace
subset straight from your **Kaggle datasets** - no Google Drive upload needed.

**Steps:**
1. Runtime -> Change runtime type -> **GPU** (T4 is fine).
2. Run all.
3. When prompted, upload your **kaggle.json** (Kaggle -> Settings -> Create New Token).
   It is used only to download the dataset and is never saved anywhere.
4. Results (GE curve + plot + JSON) are saved and offered for download at the end.

Switch experiment in the **CONFIG** cell:
`E2d_pqm4_value` (value model) | `E3_pqm4_hw` (HW model) | reference via `hw_fqmul`.
"""))
cells.append(code(
"""# 1) Kaggle auth (upload kaggle.json when prompted; not stored in the notebook/repo)
import os
!pip -q install kaggle
from google.colab import files
print('Upload your kaggle.json:')
up = files.upload()
os.makedirs('/root/.kaggle', exist_ok=True)
import shutil
name = [k for k in up if k.endswith('.json')][0]
shutil.move(name, '/root/.kaggle/kaggle.json'); os.chmod('/root/.kaggle/kaggle.json', 0o600)
print('kaggle.json installed.')"""))
cells.append(code(
"""# 2) Download the trace subset from Kaggle (fast; independent of the GPU queue)
DATASET = 'vidhunks/mlkem-em-pqm4b'     # pqm4 subset, coefs 0 & 1
DATA_DIR = '/content/data'
os.makedirs(DATA_DIR, exist_ok=True)
!kaggle datasets download -d {DATASET} -p {DATA_DIR} --unzip
print('files:', sorted(os.listdir(DATA_DIR)))"""))
cells.append(code(
"""# ===== CONFIG =====
EXPERIMENT  = 'E2d_pqm4_value'   # checkpoint/result label
LABEL_MODEL = 'value_hi'         # 'hw_fqmul' | 'hw_rawhi' | 'value_hi'
SHIFT = 20                       # bit offset into raw product (hw_rawhi / value_hi)
NCLASS = 256                     # 13 hw_fqmul | 17 hw_rawhi | 256 value_hi
COEF = 0
EPOCHS = 75; BATCH = 128; LR = 1e-3; SEED = 0
CKPT = '/content/ckpt_%s.pt' % EXPERIMENT   # ephemeral; rerun if the session drops"""))
cells.append(code(
"""import numpy as np, torch, torch.nn as nn, time, json
Q=3329; RINV=pow(65536,-1,Q)
dev='cuda' if torch.cuda.is_available() else 'cpu'; print('device', dev)
if dev=='cpu': print('WARNING: no GPU - set Runtime -> Change runtime type -> GPU')
np.random.seed(SEED); torch.manual_seed(SEED)
_HW=np.array([bin(i).count('1') for i in range(1<<16)],np.int64)
def label_fn(a,b):
    a=a.astype(np.int64); b=b.astype(np.int64)
    if LABEL_MODEL=='hw_fqmul': return _HW[(a*b%Q)*RINV%Q]
    p=(a*b)&0xFFFFFFFF
    if LABEL_MODEL=='hw_rawhi': return _HW[(p>>SHIFT)&0xFFFF]
    if LABEL_MODEL=='value_hi': return ((p>>SHIFT)&0xFF).astype(np.int64)
    raise ValueError(LABEL_MODEL)"""))
cells.append(code(
"""def L(n): return np.load(os.path.join(DATA_DIR,n))
Xtr=L('prof_traces.npy').astype(np.float32)
a=L('prof_a%d.npy'%COEF).reshape(-1); b=L('prof_b%d.npy'%COEF).reshape(-1)
Xat=L('atk_traces.npy').astype(np.float32)
bat=L('atk_b%d.npy'%COEF).reshape(-1); true_a=int(L('atk_a%d.npy'%COEF).reshape(-1)[0])
ytr=label_fn(a,b)
mu=Xtr.mean(0,keepdims=True); sd=Xtr.std(0,keepdims=True)+1e-8
Xtr=(Xtr-mu)/sd; Xat=(Xat-mu)/sd; W=Xtr.shape[1]
print('profile',Xtr.shape,'attack',Xat.shape,'true a',true_a,'classes',NCLASS,
      '| value classes present', len(np.unique(ytr)))"""))
cells.append(code(
"""def build():
    def blk(ci,co,k): return nn.Sequential(nn.Conv1d(ci,co,k,padding=k//2),nn.BatchNorm1d(co),nn.ReLU(),nn.AvgPool1d(4))
    class CNN(nn.Module):
        def __init__(s):
            super().__init__(); s.f=nn.Sequential(blk(1,16,11),blk(16,32,11),blk(32,64,11),blk(64,64,11))
            s.h=nn.Sequential(nn.LazyLinear(256),nn.ReLU(),nn.Linear(256,NCLASS))
        def forward(s,x): return s.h(s.f(x.unsqueeze(1)).flatten(1))
    return CNN()
def ge(logp,bk,ta,reps=20):
    N=logp.shape[0]; cand=np.arange(Q)
    pm=label_fn(np.repeat(cand[:,None],N,1), np.repeat(bk[None,:],Q,0))   # (Q,N) predicted label
    contrib=logp[np.arange(N)[None,:], pm]                                 # (Q,N) logprob of true-under-candidate
    ge_curve=np.zeros(N)
    for _ in range(reps):
        perm=np.random.permutation(N); cum=np.cumsum(contrib[:,perm],1)
        ranks=(cum> cum[ta][None,:]).sum(0)
        ge_curve+=ranks
    ge_curve/=reps
    ttd=next((i+1 for i,v in enumerate(ge_curve) if v<=0.5 and all(ge_curve[i:]<=0.5)), -1)
    return ge_curve, ttd"""))
cells.append(code(
"""m=build().to(dev); m(torch.zeros(2,W,device=dev))
opt=torch.optim.Adam(m.parameters(),LR); lf=nn.CrossEntropyLoss(); start=0
if os.path.exists(CKPT):
    bb=torch.load(CKPT,map_location=dev); m.load_state_dict(bb['model']); opt.load_state_dict(bb['opt']); start=bb['epoch']+1; print('resumed epoch',start)
ds=torch.utils.data.TensorDataset(torch.tensor(Xtr),torch.tensor(ytr))
dl=torch.utils.data.DataLoader(ds,BATCH,shuffle=True,drop_last=True)
Xat_t=torch.tensor(Xat).to(dev)
t0=time.time()
for ep in range(start,EPOCHS):
    m.train()
    for xb,yb in dl:
        xb=xb.to(dev); yb=yb.to(dev); opt.zero_grad(); loss=lf(m(xb),yb); loss.backward(); opt.step()
    torch.save({'model':m.state_dict(),'opt':opt.state_dict(),'epoch':ep}, CKPT)
    if ep%10==0 or ep==EPOCHS-1:
        m.eval()
        with torch.no_grad(): lp=torch.log_softmax(m(Xat_t),1).cpu().numpy()
        g,t=ge(lp,bat,true_a); print('epoch %d/%d loss %.3f | GE_min %.1f TTD %d (%.1f min)'%(ep,EPOCHS-1,float(loss),g.min(),t,(time.time()-t0)/60))"""))
cells.append(code(
"""m.eval()
with torch.no_grad(): lp=torch.log_softmax(m(Xat_t),1).cpu().numpy()
g,t=ge(lp,bat,true_a)
np.save('/content/%s_ge.npy'%EXPERIMENT,g)
res={'exp':EXPERIMENT,'label':LABEL_MODEL,'coef':COEF,'true_a':true_a,
     'ge_first':float(g[0]),'ge_last':float(g[-1]),'ge_min':float(g.min()),'ttd':t}
json.dump(res, open('/content/%s_result.json'%EXPERIMENT,'w'), indent=2); print('RESULT', res)
import matplotlib.pyplot as plt
plt.figure(figsize=(6,3)); plt.plot(np.arange(1,len(g)+1),g); plt.axhline(0.5,ls=':',c='r')
plt.xlabel('attack traces'); plt.ylabel('guessing entropy'); plt.title(EXPERIMENT); plt.tight_layout()
plt.savefig('/content/%s_ge.png'%EXPERIMENT,dpi=130); plt.show()
from google.colab import files
for f in ['%s_ge.npy'%EXPERIMENT,'%s_result.json'%EXPERIMENT,'%s_ge.png'%EXPERIMENT]:
    files.download('/content/'+f)"""))
nb={"cells":cells,"metadata":{"accelerator":"GPU","colab":{"provenance":[]},
    "kernelspec":{"name":"python3","display_name":"Python 3"},"language_info":{"name":"python"}},
    "nbformat":4,"nbformat_minor":0}
open(r'G:\final-paper\finalsem-paper\code\colab_mlkem_sca.ipynb','w',encoding='utf-8').write(json.dumps(nb,indent=1))
print('wrote notebook with',len(cells),'cells')
