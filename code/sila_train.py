"""SILA-Net training / evaluation driver (Phases 5-7).

Self-contained engine the experiment runners import:
  - load_impl(root,target)         : load one implementation (ref/pqm4) windowed at CPA POI
  - train_sila(...)                : train SILA-Net with toggleable losses (CE/sem/ssl/dis/unc)
  - guessing_entropy(...)          : GE curve over attack traces; ttd_stable
  - run_indomain / run_fewshot / run_transfer

Honesty guardrails baked in:
  - all loss weights are fixed config, chosen on VALIDATION (a held-out split of profiling),
    NEVER on attack-set GE.
  - final-epoch model is evaluated (no epoch selection on GE).
  - reports GE_final + stable TTD; multi-seed handled by the caller.

CPU-runnable for smoke tests (tiny subset); full runs go to Kaggle GPU (sila_kernel).
Data roots are arguments so the same code runs locally and on Kaggle.
"""
import os, time, json, argparse, numpy as np, torch, torch.nn as nn
from sila_net import (SILANet, ce_loss, semantic_supcon, disentangle_loss,
                      ssl_masked_recon, uncertainty_reg, same_domain_compat)

Q = 3329; RINV = pow(65536, -1, Q)
_HW = np.array([bin(i).count('1') for i in range(1 << 16)], np.int64)
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
# T4 speedups (numerically identical: keep data GPU-resident so there is no per-batch H2D copy,
# and let cuDNN pick the fastest conv algo for our fixed batch/length).
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
log = lambda *a: print('[%s][SILA]' % time.strftime('%H:%M:%S'), *a, flush=True)

def hw_fqmul(a, b): return _HW[(a.astype(np.int64) * b.astype(np.int64) % Q) * RINV % Q]
def hw_hi16(a, b):  return _HW[((a.astype(np.int64) * b.astype(np.int64)) & 0xFFFFFFFF) >> 16 & 0xFFFF]
TARGETS = {'reference': (hw_fqmul, 13), 'pqm4': (hw_hi16, 17)}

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
        between += nc * (T[m].mean(0) - mu) ** 2; wsum += nc * T[m].var(0)
    return int(np.nanargmax((between / n) / ((wsum / n) + 1e-12)))

def load_impl(root, target, W=700):
    """Load one implementation, window at its own CPA/SNR POI, z-score by profiling stats."""
    hwf, nc = TARGETS[target]
    Xtr = np.load(os.path.join(root, 'prof_traces.npy')).astype(np.float32)
    a = np.load(os.path.join(root, 'prof_a0.npy')).reshape(-1)
    b = np.load(os.path.join(root, 'prof_b0.npy')).reshape(-1)
    Xat = np.load(os.path.join(root, 'atk_traces.npy')).astype(np.float32)
    bat = np.load(os.path.join(root, 'atk_b0.npy')).reshape(-1)
    ta = int(np.load(os.path.join(root, 'atk_a0.npy')).reshape(-1)[0])
    ytr = hwf(a, b).astype(np.int64)
    poi = snr_poi(Xtr, ytr); lo = max(0, poi - W // 2)
    Xw = Xtr[:, lo:lo + W]; Xaw = Xat[:, lo:lo + W]
    mu = Xw.mean(0, keepdims=True); sd = Xw.std(0, keepdims=True) + 1e-8
    return dict(Xtr=((Xw - mu) / sd).astype(np.float32), ytr=ytr,
                Xat=((Xaw - mu) / sd).astype(np.float32), bat=bat, ta=ta, nc=nc, hwf=hwf)

def guessing_entropy(net, Xat, bat, ta, hwf, nc, n_orders=20):
    net.eval(); Na = len(bat); cand = np.arange(Q)
    pm = hwf(np.repeat(cand[:, None], Na, 1), np.repeat(bat[None, :], Q, 0))
    with torch.no_grad():
        lp = np.concatenate([torch.log_softmax(
            net(torch.tensor(Xat[i:i + 512]).unsqueeze(1).to(DEV)), 1).cpu().numpy()
            for i in range(0, Na, 512)])
    contrib = lp[np.arange(Na)[None, :], pm]; accs = []; rng = np.random.RandomState(9)
    for _ in range(n_orders):
        pr = rng.permutation(Na); cum = np.cumsum(contrib[:, pr], 1)
        accs.append((cum > cum[ta][None, :]).sum(0))
    return np.mean(accs, 0)

def train_sila(data, seed=0, epochs=25, batch=256, components=('shared', 'private', 'ssl'),
               w=dict(sem=0.2, ssl=0.5, dis=0.1, unc=0.05), ssl_pretrain_ep=0,
               val_frac=0.1, init_state=None, ssl_pool=None, pool='gap', verbose=True):
    """Train SILA-Net on one implementation's profiling set. Returns (net, val_acc).

    ssl_pretrain_ep: optional self-supervised warmup epochs (unlabelled masked-recon).
    ssl_pool: optional tensor of UNLABELLED traces for SSL pretraining. If given, SSL uses
        this pool instead of the (possibly tiny) labelled training split -- this is what the
        label-efficiency protocol needs: pretrain on ALL unlabelled traces, supervise on few.
    init_state: optional state_dict to warm-start (for fine-tune transfer).
    Validation split is carved from profiling ONLY; attack set is never touched in training.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    X = torch.tensor(data['Xtr']); Y = torch.tensor(data['ytr'])
    n = len(X); nval = int(n * val_frac); perm = torch.randperm(n)
    vi, ti = perm[:nval], perm[nval:]
    # keep training tensors GPU-resident for the whole run (no per-batch host->device copy)
    Xt, Yt, Xv, Yv = X[ti].to(DEV), Y[ti].to(DEV), X[vi].to(DEV), Y[vi].to(DEV)
    dom = torch.zeros(batch, dtype=torch.long, device=DEV)  # single-domain; matrix caller mixes
    net = SILANet(data['nc'], components=components, pool=pool).to(DEV)
    net(torch.zeros(2, 1, X.shape[1]).to(DEV))
    if init_state is not None: net.load_state_dict(init_state, strict=False)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    # optional SSL pretraining (unlabelled). Pool = full unlabelled set if provided, else the
    # labelled training split. Never includes the held-out val or the attack set.
    Xssl = (ssl_pool if ssl_pool is not None else Xt).to(DEV)
    for ep in range(ssl_pretrain_ep):
        net.train(); pp = torch.randperm(len(Xssl), device=DEV)
        for i in range(0, len(Xssl) - batch + 1, batch):
            xb = Xssl[pp[i:i + batch]].unsqueeze(1)
            opt.zero_grad(); ssl_masked_recon(net, xb).backward(); opt.step()
    if ssl_pretrain_ep: opt = torch.optim.Adam(net.parameters(), 1e-3); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    for ep in range(epochs):
        net.train(); pp = torch.randperm(len(Xt), device=DEV)
        for i in range(0, len(Xt) - batch + 1, batch):
            idx = pp[i:i + batch]
            xb = Xt[idx].unsqueeze(1); yb = Yt[idx]
            _, _, z_s, z_p = net.encode(xb); logits = net.head(torch.cat([z_s, z_p], 1))
            loss = ce_loss(logits, yb)
            if 'shared' in components and w['sem'] > 0:
                loss = loss + w['sem'] * semantic_supcon(net.proj(z_s), yb, dom.to(DEV), same_domain_compat)
            if w['dis'] > 0 and 'shared' in components and 'private' in components:
                loss = loss + w['dis'] * disentangle_loss(z_s, z_p)
            if 'ssl' in components and w['ssl'] > 0:
                loss = loss + w['ssl'] * ssl_masked_recon(net, xb)
            if w['unc'] > 0:
                loss = loss + w['unc'] * uncertainty_reg(net.forward_cal(xb))
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    # validation accuracy (model-selection signal; NOT attack GE)
    net.eval()
    with torch.no_grad():
        va = (net(Xv.unsqueeze(1)).argmax(1) == Yv).float().mean().item() if nval else float('nan')
    if verbose: log('trained seed=%d ep=%d val_acc=%.3f (%s)' % (seed, epochs, va, ','.join(components)))
    return net, va

def _summ(net, data, seed, extra):
    g = guessing_entropy(net, data['Xat'], data['bat'], data['ta'], data['hwf'], data['nc'])
    r = dict(seed=seed, ge_final=round(float(g[-1]), 2), ttd_stable=ttd_stable(g),
             params=int(sum(p.numel() for p in net.parameters())))
    r.update(extra); return r

def run_indomain(root, target, seeds=(0,), **kw):
    data = load_impl(root, target); rows = []
    for s in seeds:
        net, va = train_sila(data, seed=s, **kw)
        rows.append(_summ(net, data, s, dict(target=target, mode='indomain', val_acc=round(va, 3))))
        log('  indomain %s seed%d GE=%.2f TTD=%s' % (target, s, rows[-1]['ge_final'], rows[-1]['ttd_stable']))
    return rows


# ---------------------------------------------------------------- CNN baseline
class CNNBaseline(nn.Module):
    """Plain 4-block CNN (same family as the paper's attack model) for few-shot comparison."""
    def __init__(s, nc):
        super().__init__()
        def blk(ci, co, k): return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.ReLU(), nn.AvgPool1d(2))
        s.f = nn.Sequential(blk(1, 16, 11), blk(16, 32, 11), blk(32, 64, 7))
        s.h = nn.Sequential(nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, nc))
    def forward(s, x): return s.h(s.f(x))


def train_cnn(data, seed=0, epochs=25, batch=256, frac=1.0):
    torch.manual_seed(seed); np.random.seed(seed)
    n = int(len(data['Xtr']) * frac)
    X = torch.tensor(data['Xtr'][:n]).to(DEV); Y = torch.tensor(data['ytr'][:n]).to(DEV)
    net = CNNBaseline(data['nc']).to(DEV); net(torch.zeros(2, 1, X.shape[1]).to(DEV))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)); lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        net.train(); pp = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X) - batch + 1, batch):
            idx = pp[i:i + batch]; opt.zero_grad()
            lf(net(X[idx].unsqueeze(1)), Y[idx]).backward(); opt.step()
        sch.step()
    return net


def run_fewshot(root, target, fracs=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2),
                epochs=25, ssl_pretrain_ep=15, pool='gap', w=None, on_update=None):
    """Label-efficiency: at each labelled fraction, compare plain CNN vs SILA-Net.

    SILA pretrains (SSL, unlabelled) on the FULL profiling set, then fine-tunes on `frac`
    labels; CNN trains supervised on `frac` labels only. The hypothesis (credible win):
    SILA reaches rank-1 with fewer labels. Honest: report GE/TTD for both; multi-seed.
    """
    data = load_impl(root, target); rows = []
    full_pool = torch.tensor(data['Xtr'])  # ALL profiling traces, used UNLABELLED for SSL
    skw = dict(pool=pool)
    if w is not None: skw['w'] = w       # optional CE-dominant recipe (chosen on validation)
    for s in seeds:
        # SSL pretraining on the full unlabelled pool is IDENTICAL across label fractions for a
        # given seed, so do it ONCE per seed and reuse (a ~6x cut in SSL compute; same protocol).
        pre_state = None
        if ssl_pretrain_ep:
            pnet, _ = train_sila(data, seed=s, epochs=0, ssl_pretrain_ep=ssl_pretrain_ep,
                                 ssl_pool=full_pool, verbose=False, **skw)
            pre_state = {k: v.detach().cpu().clone() for k, v in pnet.state_dict().items()}
        for frac in fracs:
            # CNN baseline on frac labels
            cnn = train_cnn(data, seed=s, epochs=epochs, frac=frac)
            g = guessing_entropy(cnn, data['Xat'], data['bat'], data['ta'], data['hwf'], data['nc'])
            rows.append(dict(model='cnn', frac=frac, seed=s, ge_final=round(float(g[-1]), 2),
                             ttd_stable=ttd_stable(g), target=target))
            # SILA: warm-start from the per-seed SSL pretrain, then supervise on frac labels only
            dsub = dict(data); dsub['Xtr'] = data['Xtr'][:int(len(data['Xtr']) * frac)]
            dsub['ytr'] = data['ytr'][:int(len(data['ytr']) * frac)]
            net, va = train_sila(dsub, seed=s, epochs=epochs, ssl_pretrain_ep=0,
                                 init_state=pre_state, verbose=False, **skw)
            g = guessing_entropy(net, data['Xat'], data['bat'], data['ta'], data['hwf'], data['nc'])
            rows.append(dict(model='sila', frac=frac, seed=s, ge_final=round(float(g[-1]), 2),
                             ttd_stable=ttd_stable(g), val_acc=round(va, 3), target=target))
            log('  fewshot %s frac=%.2f seed%d | cnn TTD=%s sila TTD=%s'
                % (target, frac, s, rows[-2]['ttd_stable'], rows[-1]['ttd_stable']))
            if on_update: on_update(rows)
    return rows


def run_ablation(root, target='reference', seeds=(0, 1, 2), epochs=25, on_update=None):
    """SILA-Net component ablation at FULL data (attention pooling throughout).

    Adds one component at a time so each contribution is visible. All configs share the
    architecture and the attention pooling; they differ only in which auxiliary losses are on.
    We report validation accuracy (the model-selection signal) AND attack GE/TTD, for every
    config and every seed -- no config is selected on attack GE.
    """
    data = load_impl(root, target); rows = []
    configs = [
        ('ce_only',   ('shared', 'private'), dict(sem=0.0, ssl=0.0, dis=0.00, unc=0.00)),
        ('+semantic', ('shared', 'private'), dict(sem=0.1, ssl=0.0, dis=0.00, unc=0.00)),
        ('+disentangle', ('shared', 'private'), dict(sem=0.1, ssl=0.0, dis=0.05, unc=0.00)),  # == v2 full
        ('+ssl',      ('shared', 'private', 'ssl'), dict(sem=0.1, ssl=0.5, dis=0.05, unc=0.00)),
        ('+uncertainty', ('shared', 'private'), dict(sem=0.1, ssl=0.0, dis=0.05, unc=0.05)),
    ]
    for s in seeds:
        for name, comps, w in configs:
            spre = 15 if 'ssl' in comps else 0
            net, va = train_sila(data, seed=s, epochs=epochs, components=comps, w=w, pool='attn',
                                 ssl_pretrain_ep=spre, verbose=False)
            g = guessing_entropy(net, data['Xat'], data['bat'], data['ta'], data['hwf'], data['nc'])
            rows.append(dict(model='sila', config=name, seed=s, ge_final=round(float(g[-1]), 2),
                             ttd_stable=ttd_stable(g), val_acc=round(va, 3), target=target))
            log('  ablation %s seed%d | val_acc=%.3f GE=%.2f TTD=%s'
                % (name, s, va, rows[-1]['ge_final'], rows[-1]['ttd_stable']))
            if on_update: on_update(rows)
    return rows


def run_transfer(ref_root, pqm4_root, fracs=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0), seeds=(0, 1, 2),
                 pre_epochs=25, ft_epochs=25, ssl_pretrain_ep=15, pool='attn', w=None, on_update=None):
    """Cross-implementation transfer: pretrain SILA on reference (abundant), few-shot on pqm4.

    This is the core 'leakage-model portability' test. Three arms per pqm4 label fraction:
      cnn            : CNN trained from scratch on `frac` pqm4 labels (plain baseline)
      sila_scratch   : SILA from scratch on pqm4 (SSL on pqm4 unlabelled + `frac` labels)
      sila_transfer  : SILA whose ENCODER was pretrained on reference, head RE-INIT for pqm4's
                       class count, fine-tuned on `frac` pqm4 labels

    arms 2 vs 3 isolate "pqm4 self-supervision" vs "reference transfer"; both use the same
    `frac` pqm4 labels, so the comparison is clean.

    Honesty guardrails:
      - the transferred weights carry REPRESENTATION only -- the head is re-initialised, so we
        never force reference's reduced-product labels onto pqm4's raw-product labels (C1).
      - final-epoch model evaluated (no GE selection); multi-seed; report all three arms.
    """
    ref = load_impl(ref_root, 'reference')
    pq = load_impl(pqm4_root, 'pqm4')
    pq_pool = torch.tensor(pq['Xtr'])
    ref_pool = torch.tensor(ref['Xtr'])
    skw = dict(pool=pool)
    if w is not None: skw['w'] = w
    rows = []
    for s in seeds:
        # pretrain the transfer source ONCE per seed on reference (full labels + SSL)
        src, _ = train_sila(ref, seed=s, epochs=pre_epochs, ssl_pretrain_ep=ssl_pretrain_ep,
                            ssl_pool=ref_pool, verbose=False, **skw)
        # drop the class-dependent head; everything else (encoder/E_s/E_p/proj/ssl_dec) transfers
        src_state = {k: v for k, v in src.state_dict().items() if not k.startswith('head')}
        for frac in fracs:
            n = int(len(pq['Xtr']) * frac)
            dsub = dict(pq); dsub['Xtr'] = pq['Xtr'][:n]; dsub['ytr'] = pq['ytr'][:n]
            # arm 1: CNN from scratch on frac pqm4 labels
            cnn = train_cnn(pq, seed=s, epochs=ft_epochs, frac=frac)
            g = guessing_entropy(cnn, pq['Xat'], pq['bat'], pq['ta'], pq['hwf'], pq['nc'])
            rows.append(dict(model='cnn', frac=frac, seed=s, ge_final=round(float(g[-1]), 2),
                             ttd_stable=ttd_stable(g), target='pqm4'))
            # arm 2: SILA from scratch on pqm4 (SSL on pqm4 unlabelled)
            net2, va2 = train_sila(dsub, seed=s, epochs=ft_epochs, ssl_pretrain_ep=ssl_pretrain_ep,
                                   ssl_pool=pq_pool, verbose=False, **skw)
            g = guessing_entropy(net2, pq['Xat'], pq['bat'], pq['ta'], pq['hwf'], pq['nc'])
            rows.append(dict(model='sila_scratch', frac=frac, seed=s, ge_final=round(float(g[-1]), 2),
                             ttd_stable=ttd_stable(g), val_acc=round(va2, 3), target='pqm4'))
            # arm 3: SILA transferred from reference (encoder warm-start, head re-init)
            net3, va3 = train_sila(dsub, seed=s, epochs=ft_epochs, ssl_pretrain_ep=0,
                                   init_state=src_state, verbose=False, **skw)
            g = guessing_entropy(net3, pq['Xat'], pq['bat'], pq['ta'], pq['hwf'], pq['nc'])
            rows.append(dict(model='sila_transfer', frac=frac, seed=s, ge_final=round(float(g[-1]), 2),
                             ttd_stable=ttd_stable(g), val_acc=round(va3, 3), target='pqm4'))
            log('  transfer->pqm4 frac=%.2f seed%d | cnn=%s scratch=%s xfer=%s'
                % (frac, s, rows[-3]['ttd_stable'], rows[-2]['ttd_stable'], rows[-1]['ttd_stable']))
            if on_update: on_update(rows)
    return rows

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', default=r'G:\final-paper\data')
    ap.add_argument('--target', default='reference')
    ap.add_argument('--epochs', type=int, default=2)      # smoke default
    ap.add_argument('--subset', type=int, default=3000)   # smoke: cap profiling
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    root = os.path.join(a.data_root, 'upload2' if a.target == 'reference' else 'upload_pqm4', 'reference')
    data = load_impl(root, a.target)
    if a.subset and a.subset < len(data['Xtr']):
        data['Xtr'] = data['Xtr'][:a.subset]; data['ytr'] = data['ytr'][:a.subset]
    log('device=%s %s prof=%s nc=%d' % (DEV, a.target, data['Xtr'].shape, data['nc']))
    net, va = train_sila(data, seed=0, epochs=a.epochs)
    r = _summ(net, data, 0, dict(target=a.target, mode='smoke', val_acc=round(va, 3)))
    log('SMOKE result:', json.dumps(r))
