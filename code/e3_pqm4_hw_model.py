#!/usr/bin/env python3
"""E2b - pqm4 attacked with its OWN (implementation-matched) leakage model.

E2 showed a reference-trained model does not transfer to pqm4. E2b answers the
other half: is pqm4 attackable at all? The reference leaks the reduced product
(fqmul); pqm4 (Cortex-M4 asm) leaks the RAW 32-bit product's high half. We label
on that and train a model FROM SCRATCH on pqm4. Same secret coefficient a0 as E1,
known b0. Per-epoch atomic checkpoint + SIGTERM/SIGINT resume."""
import os, json, time, glob, signal, random
import numpy as np

EXPERIMENT  = "E2b"
WORK        = os.environ.get("WORK_DIR", "/kaggle/working")
OUT         = os.path.join(WORK, "out")
CKPT_DIR    = os.path.join(OUT, "ckpt", EXPERIMENT)
RESULTS_DIR = os.path.join(OUT, "results")
MANIFEST    = os.path.join(RESULTS_DIR, "manifest.json")
DATA_ROOT   = os.environ.get("DATA_ROOT", "/kaggle/input")
SEED, EPOCHS, BATCH = 0, 60, 128
NCLASS = 17                       # HW of 16 bits -> 0..16
os.makedirs(CKPT_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
def log(*a): print("[%s][E2b]" % time.strftime("%H:%M:%S"), *a, flush=True)
_HW = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)

def hi16(a, b):                   # high 16 bits of the raw 32-bit product
    p = (a.astype(np.int64) * b.astype(np.int64)) & 0xFFFFFFFF
    return _HW[(p >> 16) & 0xFFFF]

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
            self.head = nn.Sequential(nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, n_classes))
        def forward(self, x):
            return self.head(self.f(x.unsqueeze(1)).flatten(1))
    return CNN()

def guessing_entropy(logp, b_known, true_a0, n_reps=20):
    N = logp.shape[0]; cand = np.arange(3329)
    p = (np.outer(cand, b_known.astype(np.int64))) & 0xFFFFFFFF
    hwmat = _HW[(p >> 16) & 0xFFFF]                       # (3329, N) predicted label
    contrib = logp[np.arange(N)[None, :], hwmat]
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
    need = ["prof_traces.npy","prof_a0.npy","prof_b0.npy","atk_traces.npy","atk_b0.npy","atk_a0.npy"]
    P = {n: _find(DATA_ROOT, n) for n in need}
    miss = [n for n, v in P.items() if v is None]
    if miss: log("ERROR missing", miss); return
    Xtr = np.load(P["prof_traces.npy"]).astype(np.float32)
    a0  = np.load(P["prof_a0.npy"]).reshape(-1); b0 = np.load(P["prof_b0.npy"]).reshape(-1)
    Xat = np.load(P["atk_traces.npy"]).astype(np.float32)
    bat = np.load(P["atk_b0.npy"]).reshape(-1)
    true_a0 = int(np.load(P["atk_a0.npy"]).reshape(-1)[0])
    ytr = hi16(a0, b0)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / sd; Xat = (Xat - mu) / sd
    W = Xtr.shape[1]
    log("device", dev, "| profile", Xtr.shape, "| attack", Xat.shape,
        "| classes", NCLASS, "| label hist", np.bincount(ytr, minlength=NCLASS).tolist())
    log("true a0", true_a0)

    m = build_model().to(dev); m(torch.zeros(2, W, device=dev))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
    start = 0; ck = os.path.join(CKPT_DIR, "last.pt")
    if os.path.exists(ck):
        try:
            b = torch.load(ck, map_location=dev, weights_only=False)
            m.load_state_dict(b["model"]); opt.load_state_dict(b["opt"]); start = b["epoch"] + 1
            np.random.set_state(b["rng"]); log("resumed from epoch", start)
        except Exception as e:
            log("fresh (ckpt load failed:", e, ")")

    ds = torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True)
    for ep in range(start, EPOCHS):
        m.train(); tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev); opt.zero_grad()
            loss = lossf(m(xb), yb); loss.backward(); opt.step(); tot += loss.item()
        save_atomic(ck, {"model": m.state_dict(), "opt": opt.state_dict(),
                         "epoch": ep, "rng": np.random.get_state()})
        log("epoch %d/%d loss %.4f" % (ep, EPOCHS - 1, tot / len(dl)))
        if _stop["v"]: log("stopping (signal), checkpoint saved"); return

    m.eval()
    with torch.no_grad():
        lp = torch.log_softmax(m(torch.tensor(Xat).to(dev)), 1).cpu().numpy()
    ge, ttd = guessing_entropy(lp, bat, true_a0)
    np.save(os.path.join(RESULTS_DIR, "E2b_ge.npy"), ge)
    save_json(MANIFEST, {"experiment": "E2b", "impl": "pqm4", "label": "HW(hi16 of raw product)",
                         "n_profile": int(len(ytr)), "n_attack": int(len(bat)),
                         "true_a0": true_a0, "ge_first": float(ge[0]), "ge_last": float(ge[-1]),
                         "ge_min": float(ge.min()), "traces_to_disclosure": ttd})
    log("E2b DONE | true a0 %d | TTD = %d | GE_first %.1f GE_last %.2f" %
        (true_a0, ttd, ge[0], ge[-1]))

if __name__ == "__main__":
    run()
