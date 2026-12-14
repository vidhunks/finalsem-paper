#!/usr/bin/env python3
"""E2c - pqm4 attacked with its own leakage model, scaled up.

40k profiling / 20k attack, correct label (HW of raw 32-bit product high half).
Attacks TWO secret coefficients from scratch: coef 0 (a0=679, comparable to E1)
and coef 1 (a1=1286, the stronger-leaking one). Reports traces-to-disclosure for
each. Per-coef, per-epoch atomic checkpoint; resumes by skipping coefs already in
manifest and by reloading last.pt within a coef."""
import os, json, time, glob, signal, random
import numpy as np

EXPERIMENT  = "E2c"
WORK        = os.environ.get("WORK_DIR", "/kaggle/working")
OUT         = os.path.join(WORK, "out")
CKPT_DIR    = os.path.join(OUT, "ckpt", EXPERIMENT)
RESULTS_DIR = os.path.join(OUT, "results")
MANIFEST    = os.path.join(RESULTS_DIR, "manifest.json")
DATA_ROOT   = os.environ.get("DATA_ROOT", "/kaggle/input")
SEED, EPOCHS, BATCH = 0, 60, 128
NCLASS = 17
COEFS  = [0, 1]
os.makedirs(CKPT_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
def log(*a): print("[%s][E2c]" % time.strftime("%H:%M:%S"), *a, flush=True)
_HW = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.int64)

def hi16(a, b):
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
    hwmat = _HW[(p >> 16) & 0xFFFF]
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
def load_manifest():
    return json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {"experiment": "E2c", "impl": "pqm4", "coefs": {}}

_stop = {"v": False}
def _sig(s, f): log("signal", s); _stop["v"] = True
signal.signal(signal.SIGTERM, _sig); signal.signal(signal.SIGINT, _sig)

def run():
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    base = ["prof_traces.npy", "atk_traces.npy"] + \
           ["prof_a%d.npy" % c for c in COEFS] + ["prof_b%d.npy" % c for c in COEFS] + \
           ["atk_a%d.npy" % c for c in COEFS] + ["atk_b%d.npy" % c for c in COEFS]
    P = {n: _find(DATA_ROOT, n) for n in base}
    miss = [n for n, v in P.items() if v is None]
    if miss: log("ERROR missing", miss); return
    Xtr = np.load(P["prof_traces.npy"]).astype(np.float32)
    Xat = np.load(P["atk_traces.npy"]).astype(np.float32)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / sd; Xat = (Xat - mu) / sd
    W = Xtr.shape[1]
    log("device", dev, "| profile", Xtr.shape, "| attack", Xat.shape)
    Xtr_t = torch.tensor(Xtr); Xat_t = torch.tensor(Xat).to(dev)

    for c in COEFS:
        man = load_manifest()
        if str(c) in man["coefs"]:
            log("skip coef", c, "(done)"); continue
        a = np.load(P["prof_a%d.npy" % c]).reshape(-1); b = np.load(P["prof_b%d.npy" % c]).reshape(-1)
        bat = np.load(P["atk_b%d.npy" % c]).reshape(-1)
        true_a = int(np.load(P["atk_a%d.npy" % c]).reshape(-1)[0])
        ytr = hi16(a, b)
        log("=== coef", c, "| true a =", true_a, "| label hist",
            np.bincount(ytr, minlength=NCLASS).tolist(), "===")
        m = build_model().to(dev); m(torch.zeros(2, W, device=dev))
        opt = torch.optim.Adam(m.parameters(), lr=1e-3); lossf = nn.CrossEntropyLoss()
        start = 0; ck = os.path.join(CKPT_DIR, "coef%d.pt" % c)
        if os.path.exists(ck):
            try:
                bb = torch.load(ck, map_location=dev, weights_only=False)
                m.load_state_dict(bb["model"]); opt.load_state_dict(bb["opt"]); start = bb["epoch"] + 1
                np.random.set_state(bb["rng"]); log("resume coef", c, "epoch", start)
            except Exception as e:
                log("fresh coef", c, "(", e, ")")
        ds = torch.utils.data.TensorDataset(Xtr_t, torch.tensor(ytr))
        dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True)
        for ep in range(start, EPOCHS):
            m.train(); tot = 0.0
            for xb, yb in dl:
                xb, yb = xb.to(dev), yb.to(dev); opt.zero_grad()
                loss = lossf(m(xb), yb); loss.backward(); opt.step(); tot += loss.item()
            save_atomic(ck, {"model": m.state_dict(), "opt": opt.state_dict(),
                             "epoch": ep, "rng": np.random.get_state()})
            if ep % 10 == 0 or ep == EPOCHS - 1:
                log("coef %d epoch %d/%d loss %.4f" % (c, ep, EPOCHS - 1, tot / len(dl)))
            if _stop["v"]: log("stopping (signal), coef", c, "checkpoint saved"); return
        m.eval()
        with torch.no_grad():
            lp = torch.log_softmax(m(Xat_t), 1).cpu().numpy()
        ge, ttd = guessing_entropy(lp, bat, true_a)
        np.save(os.path.join(RESULTS_DIR, "E2c_coef%d_ge.npy" % c), ge)
        man = load_manifest()
        man["coefs"][str(c)] = {"true_a": true_a, "n_profile": int(len(ytr)), "n_attack": int(len(bat)),
                                "ge_first": float(ge[0]), "ge_last": float(ge[-1]),
                                "ge_min": float(ge.min()), "traces_to_disclosure": ttd}
        save_json(MANIFEST, man)
        log("COEF %d DONE | true a %d | TTD = %d | GE_first %.1f GE_last %.2f GE_min %.2f" %
            (c, true_a, ttd, ge[0], ge[-1], ge.min()))
    log("E2c COMPLETE")

if __name__ == "__main__":
    run()
