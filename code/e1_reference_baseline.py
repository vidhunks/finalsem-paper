#!/usr/bin/env python3
"""Corrected profiled DL-SCA for ML-KEM reference basemul (E1).

Secret = a0 (fixed in the attack set); known = b0 (varies). Target leakage:
HW(fqmul(a0,b0)) where fqmul(x,y)=(x*y*2^-16) mod q is the chip's Montgomery
product (verified to leak, |rho|~0.40). Profile on variable-key traces, attack
the fixed-key set by scoring every candidate secret a0 against the model via the
known b0; guessing entropy = rank of the true a0 vs number of attack traces.

Resumable: checkpoints every epoch atomically and on SIGTERM/SIGINT; resumes from
the last checkpoint; skips if already recorded done in manifest.json.
Falls back to synthetic data only if the real arrays are absent (smoke test)."""
import os, sys, json, time, signal, random, glob
import numpy as np

EXPERIMENT  = os.environ.get("EXPERIMENT", "E1")
WORK        = os.environ.get("WORK_DIR", "/kaggle/working")
OUT         = os.path.join(WORK, "out")
CKPT_DIR    = os.path.join(OUT, "ckpt", EXPERIMENT)
RESULTS_DIR = os.path.join(OUT, "results")
MANIFEST    = os.path.join(RESULTS_DIR, "manifest.json")
PREV_CKPT_GLOBS = ["/kaggle/input/*/out/ckpt/%s" % EXPERIMENT, "/kaggle/input/*/ckpt/%s" % EXPERIMENT]
DATA_ROOT   = os.environ.get("DATA_ROOT", "/kaggle/input")
EPOCHS      = int(os.environ.get("EPOCHS", "60"))
BATCH       = int(os.environ.get("BATCH", "256"))
LR          = float(os.environ.get("LR", "1e-3"))
SEED        = int(os.environ.get("SEED", "0"))
Q           = 3329
RINV        = pow(65536, -1, Q)          # Montgomery 2^-16 mod q
os.makedirs(CKPT_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)

def log(*a): print("[%s][%s]" % (time.strftime("%H:%M:%S"), EXPERIMENT), *a, flush=True)
def seed_all(s):
    random.seed(s); np.random.seed(s)
    try:
        import torch; torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    except Exception: pass

# ---------- leakage model ----------
_HW = np.array([bin(i).count("1") for i in range(1 << 12)], dtype=np.int64)
def fqmul(x, y):                          # Montgomery product, centered inputs ok
    return (x.astype(np.int64) * y.astype(np.int64) % Q) * RINV % Q
def hw_fqmul(a0, b0):
    return _HW[fqmul(a0, b0)]             # Hamming weight class 0..12

def _find(root, name):
    p = os.path.join(root, name)
    if os.path.exists(p): return p
    hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
    return hits[0] if hits else None

def load_real():
    need = ["prof_traces.npy", "prof_a0.npy", "prof_b0.npy",
            "atk_traces.npy", "atk_b0.npy", "atk_a0.npy"]
    paths = {n: _find(DATA_ROOT, n) for n in need}
    if any(v is None for v in paths.values()):
        return None
    Xtr = np.load(paths["prof_traces.npy"]).astype(np.float32)
    a0  = np.load(paths["prof_a0.npy"]).reshape(-1)
    b0  = np.load(paths["prof_b0.npy"]).reshape(-1)
    Xat = np.load(paths["atk_traces.npy"]).astype(np.float32)
    bat = np.load(paths["atk_b0.npy"]).reshape(-1)
    true_a0 = int(np.load(paths["atk_a0.npy"]).reshape(-1)[0])
    ytr = hw_fqmul(a0, b0)
    return Xtr, ytr, Xat, bat, true_a0

def load_synth():
    log("WARN: real arrays not found under", DATA_ROOT, "-> SYNTHETIC smoke data")
    rng = np.random.default_rng(SEED); W = 400
    a0 = rng.integers(0, Q, 4000); b0 = rng.integers(0, Q, 4000)
    y = hw_fqmul(a0, b0)
    Xtr = rng.standard_normal((4000, W)).astype(np.float32); Xtr[:, 10] += y
    true = 1026; bat = rng.integers(0, Q, 500)
    yat = hw_fqmul(np.full(500, true), bat)
    Xat = rng.standard_normal((500, W)).astype(np.float32); Xat[:, 10] += yat
    return Xtr, y, Xat, bat, true

def standardize(X, mu=None, sd=None):
    if mu is None:
        mu = X.mean(0, keepdims=True); sd = X.std(0, keepdims=True) + 1e-8
    return (X - mu) / sd, mu, sd

# ---------- model ----------
def build_model(window, n_classes):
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
            x = self.f(x.unsqueeze(1)).flatten(1); return self.head(x)
    return CNN()

_state = {"model": None, "opt": None, "sched": None, "stop": False}
def find_resume_ckpt():
    local = os.path.join(CKPT_DIR, "last.pt")
    if os.path.exists(local): return local
    for g in PREV_CKPT_GLOBS:
        for p in sorted(glob.glob(os.path.join(g, "last.pt"))):
            if os.path.exists(p): return p
    return None
def save_ckpt(epoch, mu, sd):
    import torch
    blob = {"epoch": epoch, "model": _state["model"].state_dict(),
            "opt": _state["opt"].state_dict(),
            "sched": _state["sched"].state_dict() if _state["sched"] else None,
            "mu": mu, "sd": sd,
            "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}
    tmp = os.path.join(CKPT_DIR, "last.pt.tmp"); torch.save(blob, tmp)
    os.replace(tmp, os.path.join(CKPT_DIR, "last.pt"))
def _on_signal(signum, frame):
    log("signal", signum, "-> will checkpoint and exit"); _state["stop"] = True
signal.signal(signal.SIGTERM, _on_signal); signal.signal(signal.SIGINT, _on_signal)

def save_json_atomic(path, obj):
    tmp = path + ".tmp"; json.dump(obj, open(tmp, "w"), indent=2); os.replace(tmp, path)
def load_manifest():
    return json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {"done": {}}

# ---------- attack / guessing entropy ----------
def guessing_entropy(logp, b_known, true_a0, n_reps=20):
    N = logp.shape[0]
    cand = np.arange(Q)
    # predicted HW class for every (candidate, trace): (Q, N)
    hwmat = _HW[(np.outer(cand, b_known.astype(np.int64)) % Q) * RINV % Q]
    contrib = logp[np.arange(N)[None, :], hwmat]        # (Q, N) log-prob per trace
    ranks = np.zeros(N)
    for _ in range(n_reps):
        perm = np.random.permutation(N)
        cum = np.cumsum(contrib[:, perm], axis=1)        # (Q, N)
        true_sc = cum[true_a0][None, :]
        ranks += (cum > true_sc).sum(axis=0)
    ranks /= n_reps
    ttd = int(np.argmax(ranks <= 0.5)) + 1 if (ranks <= 0.5).any() else -1
    return ranks, ttd

def run():
    key = "%s_cnn_seed%d" % (EXPERIMENT, SEED)
    if key in load_manifest()["done"]:
        log("already done:", key, "-> skipping"); return
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    log("device", dev, "| experiment", EXPERIMENT); seed_all(SEED)
    real = load_real(); data = real if real is not None else load_synth()
    Xtr, ytr, Xat, b_known, true_a0 = data
    log("REAL DATA" if real is not None else "SYNTHETIC",
        "| profile", Xtr.shape, "| attack", Xat.shape,
        "| true a0 =", true_a0, "| label=HW(fqmul(a0,b0)) classes 0..12")
    W = Xtr.shape[1]
    model = build_model(W, 13).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    _state.update(model=model, opt=opt, sched=sched)
    start, mu, sd = 0, None, None
    rp = find_resume_ckpt()
    if rp:
        blob = torch.load(rp, map_location=dev, weights_only=False)
        model(torch.zeros(2, W, device=dev))
        model.load_state_dict(blob["model"]); opt.load_state_dict(blob["opt"])
        if blob.get("sched") and sched: sched.load_state_dict(blob["sched"])
        mu, sd = blob.get("mu"), blob.get("sd")
        np.random.set_state(blob["np_rng"]); torch.set_rng_state(blob["torch_rng"].cpu())
        start = blob["epoch"] + 1; log("RESUMED from", rp, "at epoch", start)
    else:
        model(torch.zeros(2, W, device=dev))
    Xtr, mu, sd = standardize(Xtr, mu, sd)
    ds = torch.utils.data.TensorDataset(torch.tensor(Xtr), torch.tensor(ytr))
    dl = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True)
    lossf = nn.CrossEntropyLoss()
    for ep in range(start, EPOCHS):
        model.train(); tot = 0.0
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev); opt.zero_grad()
            loss = lossf(model(xb), yb); loss.backward(); opt.step(); tot += loss.item()
        if sched: sched.step()
        save_ckpt(ep, mu, sd)
        log("epoch %d/%d loss %.4f (ckpt saved)" % (ep, EPOCHS - 1, tot / max(1, len(dl))))
        if _state["stop"]:
            log("stopping after signal at epoch", ep); return
    # ---- attack ----
    model.eval()
    Xat_s = (Xat - mu) / sd
    with torch.no_grad():
        logits = model(torch.tensor(Xat_s).to(dev))
        logp = torch.log_softmax(logits, dim=1).cpu().numpy()
    ge, ttd = guessing_entropy(logp, b_known, true_a0, n_reps=20)
    np.save(os.path.join(RESULTS_DIR, "%s_ge.npy" % key), ge)
    summary = {"experiment": EXPERIMENT, "data": "real" if real is not None else "synthetic",
               "label": "HW(fqmul(a0,b0))", "n_profile": int(len(ytr)),
               "n_attack": int(len(b_known)), "true_a0": int(true_a0),
               "ge_first": float(ge[0]), "ge_last": float(ge[-1]),
               "ge_min": float(ge.min()), "traces_to_disclosure": ttd}
    save_json_atomic(MANIFEST, {"done": {key: summary}})
    log("DONE", summary)

if __name__ == "__main__":
    run()
