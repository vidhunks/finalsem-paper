"""Baseline deep-SCA backbones for the SILA-Net comparison (Phase 6).

A credible Neurocomputing submission must compare SILA-Net against the standard
time-series / SCA backbones, not just a plain CNN. This module provides:
  - ResNet1D      : residual 1D CNN
  - InceptionTime : multi-kernel Inception blocks with residual connections
  - TCN           : dilated causal temporal conv network
and a uniform trainer (same optimiser/schedule/epochs as SILA for a fair fight).

The DANN domain-adversarial baseline and the SILA component ablations
(shared-only / private-only / plain-contrastive) live with the transfer driver,
since they only make sense in the cross-implementation setting.

Honesty: identical training budget and evaluation (GE/TTD) across every model;
final-epoch model scored; multi-seed handled by the caller. Data is kept
GPU-resident (no per-batch copy); numerically identical to the CPU path.
"""
import time, numpy as np, torch, torch.nn as nn
from sila_train import (DEV, load_impl, guessing_entropy, ttd_stable)

log = lambda *a: print('[%s][BASE]' % time.strftime('%H:%M:%S'), *a, flush=True)


# ---------------------------------------------------------------- ResNet1D
class _ResBlock1D(nn.Module):
    def __init__(s, ci, co, k=7, stride=1):
        super().__init__()
        s.c1 = nn.Conv1d(ci, co, k, stride=stride, padding=k // 2); s.b1 = nn.BatchNorm1d(co)
        s.c2 = nn.Conv1d(co, co, k, padding=k // 2); s.b2 = nn.BatchNorm1d(co)
        s.down = (nn.Sequential(nn.Conv1d(ci, co, 1, stride=stride), nn.BatchNorm1d(co))
                  if (ci != co or stride != 1) else None)
        s.r = nn.ReLU()
    def forward(s, x):
        idt = x if s.down is None else s.down(x)
        y = s.r(s.b1(s.c1(x))); y = s.b2(s.c2(y))
        return s.r(y + idt)


class ResNet1D(nn.Module):
    def __init__(s, nc):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(1, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2))
        s.layers = nn.Sequential(_ResBlock1D(32, 32), _ResBlock1D(32, 64, stride=2), _ResBlock1D(64, 128, stride=2))
        s.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, nc))
    def forward(s, x): return s.head(s.layers(s.stem(x)))


# ---------------------------------------------------------------- InceptionTime
class _InceptionModule(nn.Module):
    def __init__(s, ci, nf=32, bottleneck=32):
        super().__init__()
        s.bottleneck = nn.Conv1d(ci, bottleneck, 1, bias=False) if ci > 1 else None
        bi = bottleneck if s.bottleneck is not None else ci
        s.convs = nn.ModuleList([nn.Conv1d(bi, nf, k, padding=k // 2, bias=False) for k in (39, 19, 9)])
        s.mp = nn.Sequential(nn.MaxPool1d(3, 1, padding=1), nn.Conv1d(ci, nf, 1, bias=False))
        s.bn = nn.BatchNorm1d(nf * 4); s.r = nn.ReLU()
    def forward(s, x):
        y = s.bottleneck(x) if s.bottleneck is not None else x
        outs = [c(y) for c in s.convs] + [s.mp(x)]
        return s.r(s.bn(torch.cat(outs, 1)))


class InceptionTime(nn.Module):
    def __init__(s, nc, depth=6):
        super().__init__()
        s.mods = nn.ModuleList(); s.shortcuts = nn.ModuleList(); ci = 1
        s.res_at = set(range(2, depth, 3))      # residual every 3 modules (as in the paper)
        s.res_src = {}; prev_res_ci = 1
        for d in range(depth):
            s.mods.append(_InceptionModule(ci))
            if d in s.res_at:
                s.shortcuts.append(nn.Sequential(nn.Conv1d(prev_res_ci, 128, 1, bias=False), nn.BatchNorm1d(128)))
                s.res_src[d] = len(s.shortcuts) - 1; prev_res_ci = 128
            ci = 128
        s.r = nn.ReLU()
        s.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, nc))
    def forward(s, x):
        res = x; y = x
        for d, m in enumerate(s.mods):
            y = m(y)
            if d in s.res_src:
                y = s.r(y + s.shortcuts[s.res_src[d]](res)); res = y
        return s.head(y)


# ---------------------------------------------------------------- TCN
class _TCNBlock(nn.Module):
    def __init__(s, ci, co, d, k=7, p=0.1):
        super().__init__(); s.pad = (k - 1) * d
        s.c1 = nn.Conv1d(ci, co, k, padding=s.pad, dilation=d); s.bn1 = nn.BatchNorm1d(co)
        s.c2 = nn.Conv1d(co, co, k, padding=s.pad, dilation=d); s.bn2 = nn.BatchNorm1d(co)
        s.r = nn.ReLU(); s.do = nn.Dropout(p)
        s.down = nn.Conv1d(ci, co, 1) if ci != co else None
    def forward(s, x):
        y = s.c1(x)[:, :, :-s.pad]; y = s.do(s.r(s.bn1(y)))
        y = s.c2(y)[:, :, :-s.pad]; y = s.do(s.r(s.bn2(y)))
        idt = x if s.down is None else s.down(x)
        return s.r(y + idt)


class TCN(nn.Module):
    def __init__(s, nc, chans=(32, 64, 64), k=7):
        super().__init__()
        layers = []; ci = 1
        for i, co in enumerate(chans):
            layers.append(_TCNBlock(ci, co, d=2 ** i, k=k)); ci = co
        s.net = nn.Sequential(*layers)
        s.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(ci, nc))
    def forward(s, x): return s.head(s.net(x))


BACKBONES = {'resnet1d': ResNet1D, 'inceptiontime': InceptionTime, 'tcn': TCN}


# ---------------------------------------------------------------- DANN (domain-adversarial)
class _GradReverse(torch.autograd.Function):
    """Gradient Reversal Layer (Ganin & Lempitsky): identity forward, negated-scaled grad back."""
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = float(lamb); return x.view_as(x)
    @staticmethod
    def backward(ctx, g):
        return -ctx.lamb * g, None


def grad_reverse(x, lamb=1.0): return _GradReverse.apply(x, lamb)


class DANN(nn.Module):
    """Domain-Adversarial Neural Network baseline for cross-implementation transfer.

    A shared feature extractor feeds (a) a task/label head and (b) a domain classifier behind
    a gradient-reversal layer, so features are pushed to be implementation-invariant. This is
    the standard DA baseline SILA-Net's semantic-alignment must be compared against. Because
    reference and pqm4 use DIFFERENT leakage models (13- vs 17-class HW), the label head is
    target-specific; DANN only shares the FEATURES across domains -- which is exactly the
    hypothesis under test (can implementation-invariant features alone transfer, without the
    semantic-compatibility constraint C1?). Training wiring lives with the transfer-baselines
    phase; this defines the architecture + GRL.
    """
    def __init__(s, nc, ndom=2):
        super().__init__()
        def blk(ci, co, k): return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2),
                                                 nn.BatchNorm1d(co), nn.ReLU(), nn.AvgPool1d(2))
        s.feat = nn.Sequential(blk(1, 16, 11), blk(16, 32, 11), blk(32, 64, 7),
                               nn.AdaptiveAvgPool1d(1), nn.Flatten())
        s.label = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, nc))
        s.domain = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, ndom))
    def forward(s, x, lamb=0.0):
        f = s.feat(x)
        return s.label(f), s.domain(grad_reverse(f, lamb))


def train_backbone(data, model_name, seed=0, epochs=25, batch=256, frac=1.0):
    """Supervised training of one backbone on `frac` of the profiling labels (GPU-resident)."""
    torch.manual_seed(seed); np.random.seed(seed)
    n = int(len(data['Xtr']) * frac)
    X = torch.tensor(data['Xtr'][:n]).to(DEV); Y = torch.tensor(data['ytr'][:n]).to(DEV)
    net = BACKBONES[model_name](data['nc']).to(DEV); net(torch.zeros(2, 1, X.shape[1]).to(DEV))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)); lf = nn.CrossEntropyLoss()
    for ep in range(epochs):
        net.train(); pp = torch.randperm(len(X), device=DEV)
        for i in range(0, len(X) - batch + 1, batch):
            idx = pp[i:i + batch]; opt.zero_grad()
            lf(net(X[idx].unsqueeze(1)), Y[idx]).backward(); opt.step()
        sch.step()
    return net


def run_baselines(root, target, models=('resnet1d', 'inceptiontime', 'tcn'), seeds=(0, 1, 2),
                  epochs=25, on_update=None):
    """Train each backbone in-domain and report GE_final / stable-TTD (multi-seed)."""
    data = load_impl(root, target); rows = []
    for mn in models:
        for s in seeds:
            net = train_backbone(data, mn, seed=s, epochs=epochs)
            g = guessing_entropy(net, data['Xat'], data['bat'], data['ta'], data['hwf'], data['nc'])
            rows.append(dict(model=mn, seed=s, ge_final=round(float(g[-1]), 2), ttd_stable=ttd_stable(g),
                             params=int(sum(p.numel() for p in net.parameters())), target=target))
            log('  %s %s seed%d GE=%.2f TTD=%s' % (mn, target, s, rows[-1]['ge_final'], rows[-1]['ttd_stable']))
            if on_update: on_update(rows)
    return rows


if __name__ == '__main__':
    # CPU smoke: build each backbone, forward random input, check logits shape.
    L, nc = 700, 13
    x = torch.randn(4, 1, L)
    for name, cls in BACKBONES.items():
        net = cls(nc); net(torch.zeros(2, 1, L))
        out = net(x); npar = sum(p.numel() for p in net.parameters())
        print('%-14s OK | params=%7d | out=%s' % (name, npar, tuple(out.shape)))
    d = DANN(nc); yl, yd = d(x, lamb=1.0)
    (yl.sum() + yd.sum()).backward()   # GRL backward path exercised
    print('%-14s OK | params=%7d | label=%s domain=%s' %
          ('dann', sum(p.numel() for p in d.parameters()), tuple(yl.shape), tuple(yd.shape)))
