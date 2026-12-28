"""A11 architecture-family sweep, multi-seed and GPU-capable.

Faithful multi-seed version of a11_arch_family.py (same five architectures, same windowed
input, same profiling/attack split, label and GE estimator), used to answer the review's
request that Table III not rest on a single seed. Runs 5 architectures x N seeds per target
and returns one row per (target, arch, seed); aggregation (mean/std) is done when folding.

Honest framing is unchanged from the single-seed script: this is a capacity/inductive-bias
sweep, NOT a search for a model that "breaks" pqm4. If no architecture recovers pqm4 across
seeds, that REINFORCES the predictor-SNR/information bound; we do not tune to manufacture a
break. Paths are parametrised and files are opened with os.path.join so the same code runs
on Windows (local) and Linux (Kaggle mounts).
"""
import os, time, json, numpy as np, torch, torch.nn as nn

Q = 3329; RINV = pow(65536, -1, Q)
_HW = np.array([bin(i).count('1') for i in range(1 << 16)], np.int64)
log = lambda *a: print('[%s][A11ms]' % time.strftime('%H:%M:%S'), *a, flush=True)

def hw_fqmul(a, b): return _HW[(a.astype(np.int64) * b.astype(np.int64) % Q) * RINV % Q]
def hw_hi16(a, b):  return _HW[((a.astype(np.int64) * b.astype(np.int64)) & 0xFFFFFFFF) >> 16 & 0xFFFF]

def ttd_stable(g):
    for idx in np.where(g <= 0.5)[0]:
        if (g[idx:] <= 0.5).all(): return int(idx) + 1
    return -1

def snr_poi(T, y):
    cls = np.unique(y); mu = T.mean(0); n = len(y)
    between = np.zeros(T.shape[1]); wsum = np.zeros(T.shape[1])
    for c in cls:
        m = (y == c); nc = m.sum()
        if nc < 2: continue
        mc = T[m].mean(0); between += nc * (mc - mu) ** 2; wsum += nc * T[m].var(0)
    return int(np.nanargmax((between / n) / ((wsum / n) + 1e-12)))

# ---- architectures (identical to a11_arch_family.py) ----
class CNN(nn.Module):
    def __init__(s, nc):
        super().__init__()
        def blk(ci, co, k): return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.ReLU(), nn.AvgPool1d(2))
        s.f = nn.Sequential(blk(1, 16, 11), blk(16, 32, 11), blk(32, 64, 7))
        s.h = nn.Sequential(nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, nc))
    def forward(s, x): return s.h(s.f(x))
class ResBlock(nn.Module):
    def __init__(s, ci, co, k=7):
        super().__init__(); s.c1 = nn.Conv1d(ci, co, k, padding=k // 2); s.b1 = nn.BatchNorm1d(co)
        s.c2 = nn.Conv1d(co, co, k, padding=k // 2); s.b2 = nn.BatchNorm1d(co)
        s.sc = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity(); s.r = nn.ReLU()
    def forward(s, x): return s.r(s.b2(s.c2(s.r(s.b1(s.c1(x))))) + s.sc(x))
class ResNet1D(nn.Module):
    def __init__(s, nc):
        super().__init__(); s.f = nn.Sequential(ResBlock(1, 16), nn.AvgPool1d(2), ResBlock(16, 32), nn.AvgPool1d(2), ResBlock(32, 64), nn.AdaptiveAvgPool1d(1))
        s.h = nn.Sequential(nn.Flatten(), nn.Linear(64, nc))
    def forward(s, x): return s.h(s.f(x))
class Incep(nn.Module):
    def __init__(s, ci, co):
        super().__init__(); b = co // 3
        s.b1 = nn.Conv1d(ci, b, 9, padding=4); s.b2 = nn.Conv1d(ci, b, 19, padding=9); s.b3 = nn.Conv1d(ci, co - 2 * b, 39, padding=19)
        s.bn = nn.BatchNorm1d(co); s.r = nn.ReLU()
    def forward(s, x): return s.r(s.bn(torch.cat([s.b1(x), s.b2(x), s.b3(x)], 1)))
class InceptionTime(nn.Module):
    def __init__(s, nc):
        super().__init__(); s.f = nn.Sequential(Incep(1, 24), nn.AvgPool1d(2), Incep(24, 48), nn.AvgPool1d(2), Incep(48, 48), nn.AdaptiveAvgPool1d(1))
        s.h = nn.Sequential(nn.Flatten(), nn.Linear(48, nc))
    def forward(s, x): return s.h(s.f(x))
class TCNBlock(nn.Module):
    def __init__(s, ci, co, d, k=7):
        super().__init__(); p = (k - 1) * d // 2
        s.c1 = nn.Conv1d(ci, co, k, padding=p, dilation=d); s.b1 = nn.BatchNorm1d(co)
        s.c2 = nn.Conv1d(co, co, k, padding=p, dilation=d); s.b2 = nn.BatchNorm1d(co)
        s.sc = nn.Conv1d(ci, co, 1) if ci != co else nn.Identity(); s.r = nn.ReLU()
    def forward(s, x): return s.r(s.b2(s.c2(s.r(s.b1(s.c1(x))))) + s.sc(x))
class TCN(nn.Module):
    def __init__(s, nc):
        super().__init__(); s.f = nn.Sequential(TCNBlock(1, 24, 1), TCNBlock(24, 32, 2), TCNBlock(32, 48, 4), TCNBlock(48, 48, 8), nn.AdaptiveAvgPool1d(1))
        s.h = nn.Sequential(nn.Flatten(), nn.Linear(48, nc))
    def forward(s, x): return s.h(s.f(x))
class TrEnc(nn.Module):
    def __init__(s, nc, dm=64):
        super().__init__(); s.stem = nn.Sequential(nn.Conv1d(1, dm, 11, stride=5, padding=5), nn.BatchNorm1d(dm), nn.ReLU())
        enc = nn.TransformerEncoderLayer(dm, 4, dm * 2, batch_first=True, dropout=0.1); s.tr = nn.TransformerEncoder(enc, 2)
        s.h = nn.Sequential(nn.LayerNorm(dm), nn.Linear(dm, nc))
    def forward(s, x):
        z = s.stem(x).transpose(1, 2); z = s.tr(z).mean(1); return s.h(z)
ARCHS = {'cnn': CNN, 'resnet1d': ResNet1D, 'inceptiontime': InceptionTime, 'tcn': TCN, 'transformer': TrEnc}

def _dev():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def ge_for(net, Xat, pm, true, Na, dev):
    net.eval()
    with torch.no_grad():
        lp = np.concatenate([torch.log_softmax(net(torch.tensor(Xat[i:i + 512]).unsqueeze(1).to(dev)), 1).cpu().numpy()
                             for i in range(0, Na, 512)])
    contrib = lp[np.arange(Na)[None, :], pm]; accs = []; rng = np.random.RandomState(9)
    for _ in range(20):
        pr = rng.permutation(Na); cum = np.cumsum(contrib[:, pr], 1); accs.append((cum > cum[true][None, :]).sum(0))
    return np.mean(accs, 0)

def load(root, hwf, W=700):
    j = os.path.join
    Xtr = np.load(j(root, 'prof_traces.npy')).astype(np.float32); a = np.load(j(root, 'prof_a0.npy')).reshape(-1)
    b = np.load(j(root, 'prof_b0.npy')).reshape(-1); Xat = np.load(j(root, 'atk_traces.npy')).astype(np.float32)
    bat = np.load(j(root, 'atk_b0.npy')).reshape(-1); ta = int(np.load(j(root, 'atk_a0.npy')).reshape(-1)[0])
    ytr = hwf(a, b).astype(np.int64); poi = snr_poi(Xtr, ytr); lo = max(0, poi - W // 2)
    Xw = Xtr[:, lo:lo + W]; Xaw = Xat[:, lo:lo + W]
    mu = Xw.mean(0, keepdims=True); sd = Xw.std(0, keepdims=True) + 1e-8
    return ((Xw - mu) / sd).astype(np.float32), ytr, ((Xaw - mu) / sd).astype(np.float32), bat, ta

def train_eval(arch, nc, Xtr, ytr, Xat, bat, ta, seed, epochs=25, batch=256, dev=None):
    dev = dev or _dev()
    torch.manual_seed(seed); np.random.seed(seed)
    net = ARCHS[arch](nc).to(dev); net(torch.zeros(2, 1, Xtr.shape[1], device=dev))  # lazy init
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs); lf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr).to(dev); Yt = torch.tensor(ytr).to(dev)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr) - batch + 1, batch):
            idx = perm[i:i + batch]; opt.zero_grad()
            lf(net(Xt[idx].unsqueeze(1)), Yt[idx]).backward(); opt.step()
        sch.step()
    Na = len(bat); cand = np.arange(Q)
    pm = (hw_fqmul if nc == 13 else hw_hi16)(np.repeat(cand[:, None], Na, 1), np.repeat(bat[None, :], Q, 0))
    g = ge_for(net, Xat, pm, ta, Na, dev); npar = sum(p.numel() for p in net.parameters())
    return {'arch': arch, 'params': int(npar), 'ge_final': round(float(g[-1]), 2), 'ttd_stable': ttd_stable(g)}

def run_archfam(root, target, seeds=(0, 1, 2, 3, 4), epochs=25, W=700, on_update=None):
    """Return one row per (arch, seed) for a single target."""
    dev = _dev()
    nc = 13 if target == 'reference' else 17
    hwf = hw_fqmul if target == 'reference' else hw_hi16
    Xtr, ytr, Xat, bat, ta = load(root, hwf, W)
    log('%s loaded: prof %s win=%d true_a0=%d dev=%s' % (target, Xtr.shape, W, ta, dev))
    rows = []
    for arch in ARCHS:
        for s in seeds:
            ts = time.time(); r = train_eval(arch, nc, Xtr, ytr, Xat, bat, ta, seed=s, epochs=epochs, dev=dev)
            r.update(target=target, seed=int(s), minutes=round((time.time() - ts) / 60, 1))
            rows.append(r); log('  %-13s seed%d GE=%.2f TTD=%s (%.1f min)' % (arch, s, r['ge_final'], r['ttd_stable'], r['minutes']))
            if on_update: on_update(rows)
    return rows
