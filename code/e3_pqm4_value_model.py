#!/usr/bin/env python3
"""E2d - pqm4, VALUE-based (identity) leakage model for full-recovery attempt.

The HW model plateaued (~190). This classifies the VALUE of the raw product's
bits 20-27 (256 classes) instead of its Hamming weight, keeping the per-value
information HW discards. Train from scratch on pqm4 (40k/20k), coef 0 (a0=679).
Per-epoch atomic checkpoint + resume."""
import os, json, time, glob, signal, random
import numpy as np

EXPERIMENT  = "E2d"
WORK        = os.environ.get("WORK_DIR", "/kaggle/working")
OUT         = os.path.join(WORK, "out")
CKPT_DIR    = os.path.join(OUT, "ckpt", EXPERIMENT)
RESULTS_DIR = os.path.join(OUT, "results")
MANIFEST    = os.path.join(RESULTS_DIR, "manifest.json")
DATA_ROOT   = os.environ.get("DATA_ROOT", "/kaggle/input")
SEED, EPOCHS, BATCH = 0, 75, 128
NCLASS = 256; SHIFT = 20          # value = (raw product >> 20) & 0xFF
COEF = 0
os.makedirs(CKPT_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
def log(*a): print("[%s][E2d]" % time.strftime("%H:%M:%S"), *a, flush=True)

def val(a, b):
    p = (a.astype(np.int64) * b.astype(np.int64)) & 0xFFFFFFFF
    return ((p >> SHIFT) & 0xFF).astype(np.int64)

def _find(root, name):
    p = os.path.join(root, name)
    if os.path.exists(p): return p
    h = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
    return h[0] if h else None

def build_model(n_classes=NCLASS):
    import torch.nn as nn
    class CNN(nn.Module):
        def __init__(self):
            super().__init__()
            def blk(ci, co, k):
                return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2),
                                     nn.BatchNorm1d(co), nn.ReLU(), nn.AvgPool1d(4))
            self.f = nn.Sequential(blk(1,16,11), blk(16,32,11), blk(32,64,11), blk(64,64,11))
            self.head = nn.Sequential(nn.LazyLinear(256), nn.ReLU(), nn.Linear(256, n_classes))
        def forward(self, x):
            return self.head(self.f(x.unsqueeze(1)).flatten(1))
    return CNN()

def guessing_entropy(logp, b_known, true_a0, n_reps=20):
    N = logp.shape[0]; cand = np.arange(3329)
    predmat = val(cand[:, None], b_known[None, :])        # (3329, N) predicted value class
    contrib = logp[np.arange(N)[None, :], predmat]
    ranks = np.zeros(N)
    for _ in range(n_reps):
        perm = np.random.permutation(N)
        cum = np.cumsum(contrib[:, perm], axis=1)
        ranks += (cum > cum[true_a0][None, :]).sum(axis=0)
    ranks /= n_reps
    ttd = int(np.argmax(ranks <= 0.5)) + 1 if (ranks <= 0.5).any() else -1
    return ranks, ttd

def save_atomic(path, obj):
    import torch; t = path + ".tmp"; torch.save(obj, t); os.replace(t, path)
def save_json(path, obj):
    t = path + ".tmp"; json.dump(obj, open(t, "w"), indent=2); os.replace(t, path)

_stop = {"v": False}
def _sig(s, f): log("signal", s); _stop["v"] = True
signal.signal(signal.SIGTERM, _sig); signal.signal(signal.SIGINT, _sig)

def run():
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    need = ["prof_traces.npy", "atk_traces.npy", "prof_a%d.npy" % COEF, "prof_b%d.npy" % COEF,
            "atk_a%d.npy" % COEF, "atk_b%d.npy" % COEF]
    P = {n: _find(DATA_ROOT, n) for n in need}
    miss = [n for n, v in P.items() if v is None]
    if miss: log("ERROR missing", miss); return
    Xtr = np.load(P["prof_traces.npy"]).astype(np.float32)
    a = np.load(P["prof_a%d.npy" % COEF]).reshape(-1); b = np.load(P["prof_b%d.npy" % COEF]).reshape(-1)
    Xat = np.load(P["atk_traces.npy"]).astype(np.float32)
    bat = np.load(P["atk_b%d.npy" % COEF]).reshape(-1)
    true_a = int(np.load(P["atk_a%d.npy" % COEF]).reshape(-1)[0])
    ytr = val(a, b)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / sd; Xat = (Xat - mu) / sd
    W = Xtr.shape[1]
    nz = int((np.bincount(ytr, minlength=NCLASS) > 0).sum())
    log("device", dev, "| profile", Xtr.shape, "| attack", Xat.shape, "| value classes used", nz, "/", NCLASS)
    log("true a", true_a)

    m = build_model().to(dev); m(torch.zeros(2, W, device=dev))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
    start = 0; ck = os.path.join(CKPT_DIR, "last.pt")
    if os.path.exists(ck):
        try:
            bb = torch.load(ck, map_location=dev, weights_only=False)
            m.load_state_dict(bb["model"]); opt.load_state_dict(bb["opt"]); start = bb["epoch"] + 1
            np.random.set_state(bb["rng"]); log("resumed epoch", start)
        except Exception as e:
            log("fresh (", e, ")")
    ds = torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True)
    Xat_t = torch.tensor(Xat).to(dev)
    for ep in range(start, EPOCHS):
        m.train(); tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev); opt.zero_grad()
            loss = lossf(m(xb), yb); loss.backward(); opt.step(); tot += loss.item()
        save_atomic(ck, {"model": m.state_dict(), "opt": opt.state_dict(),
                         "epoch": ep, "rng": np.random.get_state()})
        if ep % 10 == 0 or ep == EPOCHS - 1:
            # mid-run GE probe (cheap) for visibility
            m.eval()
            with torch.no_grad():
                lp = torch.log_softmax(m(Xat_t), 1).cpu().numpy()
            ge, ttd = guessing_entropy(lp, bat, true_a, n_reps=5)
            log("epoch %d/%d loss %.3f | GE_min %.1f TTD %d" % (ep, EPOCHS-1, tot/len(dl), ge.min(), ttd))
        if _stop["v"]: log("stopping (signal), ckpt saved"); return

    m.eval()
    with torch.no_grad():
        lp = torch.log_softmax(m(Xat_t), 1).cpu().numpy()
    ge, ttd = guessing_entropy(lp, bat, true_a)
    np.save(os.path.join(RESULTS_DIR, "E2d_ge.npy"), ge)
    save_json(MANIFEST, {"experiment": "E2d", "impl": "pqm4", "coef": COEF,
                         "label": "VALUE (raw product >>%d)&0xFF" % SHIFT, "classes": NCLASS,
                         "n_profile": int(len(ytr)), "n_attack": int(len(bat)), "true_a": true_a,
                         "ge_first": float(ge[0]), "ge_last": float(ge[-1]),
                         "ge_min": float(ge.min()), "traces_to_disclosure": ttd})
    log("E2d DONE | true a %d | TTD = %d | GE_first %.1f GE_last %.2f GE_min %.2f" %
        (true_a, ttd, ge[0], ge[-1], ge.min()))

if __name__ == "__main__":
    run()
