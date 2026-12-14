#!/usr/bin/env python3
"""E2 - cross-implementation transfer (reference -> pqm4).

Takes the E1 reference-trained model and (a) attacks pqm4 zero-shot (no retraining),
then (b) fine-tunes it on increasing amounts of pqm4 data and records guessing
entropy / traces-to-disclosure at each stage. Same target as E1: HW(fqmul(a0,b0)),
secret a0 (fixed in attack set), known b0. Per-stage checkpointing; resumable by
skipping stages already in manifest.json."""
import os, json, time, glob, signal, random
import numpy as np

EXPERIMENT  = "E2"
WORK        = os.environ.get("WORK_DIR", "/kaggle/working")
OUT         = os.path.join(WORK, "out")
CKPT_DIR    = os.path.join(OUT, "ckpt", EXPERIMENT)
RESULTS_DIR = os.path.join(OUT, "results")
MANIFEST    = os.path.join(RESULTS_DIR, "manifest.json")
DATA_ROOT   = os.environ.get("DATA_ROOT", "/kaggle/input")
SEED        = 0
Q           = 3329
RINV        = pow(65536, -1, Q)
FT_SIZES    = [0, 200, 1000, 5000, 20000]   # 0 = zero-shot
FT_EPOCHS   = 15
os.makedirs(CKPT_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
def log(*a): print("[%s][E2]" % time.strftime("%H:%M:%S"), *a, flush=True)
_HW = np.array([bin(i).count("1") for i in range(1 << 12)], dtype=np.int64)
def hw_fqmul(a0, b0):
    return _HW[(a0.astype(np.int64) * b0.astype(np.int64) % Q) * RINV % Q]
def _find(root, name):
    p = os.path.join(root, name)
    if os.path.exists(p): return p
    h = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
    return h[0] if h else None

def build_model(n_classes=13):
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
    N = logp.shape[0]; cand = np.arange(Q)
    hwmat = _HW[(np.outer(cand, b_known.astype(np.int64)) % Q) * RINV % Q]
    contrib = logp[np.arange(N)[None, :], hwmat]
    ranks = np.zeros(N)
    for _ in range(n_reps):
        perm = np.random.permutation(N)
        cum = np.cumsum(contrib[:, perm], axis=1)
        ranks += (cum > cum[true_a0][None, :]).sum(axis=0)
    ranks /= n_reps
    ttd = int(np.argmax(ranks <= 0.5)) + 1 if (ranks <= 0.5).any() else -1
    return ranks, ttd

def save_json_atomic(path, obj):
    t = path + ".tmp"; json.dump(obj, open(t, "w"), indent=2); os.replace(t, path)
def load_manifest():
    return json.load(open(MANIFEST)) if os.path.exists(MANIFEST) else {"done": {}}

_stop = {"v": False}
def _on_sig(s, f): log("signal", s, "-> will stop after stage"); _stop["v"] = True
signal.signal(signal.SIGTERM, _on_sig); signal.signal(signal.SIGINT, _on_sig)

def run():
    import torch, torch.nn as nn
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    need = ["prof_traces.npy","prof_a0.npy","prof_b0.npy","atk_traces.npy","atk_b0.npy","atk_a0.npy","ref_model.pt"]
    paths = {n: _find(DATA_ROOT, n) for n in need}
    missing = [n for n, v in paths.items() if v is None]
    if missing:
        log("ERROR missing inputs:", missing, "-> cannot run E2"); return
    Xtr = np.load(paths["prof_traces.npy"]).astype(np.float32)
    a0  = np.load(paths["prof_a0.npy"]).reshape(-1); b0 = np.load(paths["prof_b0.npy"]).reshape(-1)
    Xat = np.load(paths["atk_traces.npy"]).astype(np.float32)
    bat = np.load(paths["atk_b0.npy"]).reshape(-1)
    true_a0 = int(np.load(paths["atk_a0.npy"]).reshape(-1)[0])
    ytr = hw_fqmul(a0, b0)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8   # pqm4 stats
    Xtr_s = (Xtr - mu) / sd; Xat_s = (Xat - mu) / sd
    W = Xtr.shape[1]
    log("device", dev, "| pqm4 profile", Xtr.shape, "| attack", Xat.shape, "| true a0", true_a0)

    ref_blob = torch.load(paths["ref_model.pt"], map_location=dev, weights_only=False)
    ref_state = ref_blob["model"] if isinstance(ref_blob, dict) and "model" in ref_blob else ref_blob

    def fresh_from_ref():
        m = build_model().to(dev); m(torch.zeros(2, W, device=dev))
        m.load_state_dict(ref_state); return m
    def attack(m):
        m.eval()
        with torch.no_grad():
            lp = torch.log_softmax(m(torch.tensor(Xat_s).to(dev)), 1).cpu().numpy()
        return guessing_entropy(lp, bat, true_a0)

    man = load_manifest()
    for nft in FT_SIZES:
        key = "E2_ft%d" % nft
        if key in man["done"]:
            log("skip done", key); continue
        m = fresh_from_ref()
        if nft == 0:
            tag = "zero-shot (reference model, no pqm4 training)"
        else:
            tag = "fine-tune on %d pqm4 traces, %d epochs" % (nft, FT_EPOCHS)
            idx = np.random.permutation(len(ytr))[:nft]
            ds = torch.utils.data.TensorDataset(torch.tensor(Xtr_s[idx]), torch.tensor(ytr[idx]))
            dl = torch.utils.data.DataLoader(ds, batch_size=128, shuffle=True, drop_last=len(idx) >= 128)
            opt = torch.optim.Adam(m.parameters(), lr=5e-4); lossf = nn.CrossEntropyLoss()
            m.train()
            for ep in range(FT_EPOCHS):
                for xb, yb in dl:
                    xb, yb = xb.to(dev), yb.to(dev); opt.zero_grad()
                    loss = lossf(m(xb), yb); loss.backward(); opt.step()
            torch.save({"model": m.state_dict()}, os.path.join(CKPT_DIR, "ft%d.pt" % nft))
        ge, ttd = attack(m)
        np.save(os.path.join(RESULTS_DIR, "%s_ge.npy" % key), ge)
        man = load_manifest()
        man["done"][key] = {"fine_tune_traces": nft, "mode": tag,
                            "ge_first": float(ge[0]), "ge_last": float(ge[-1]),
                            "ge_min": float(ge.min()), "traces_to_disclosure": ttd,
                            "true_a0": true_a0}
        save_json_atomic(MANIFEST, man)
        log("STAGE DONE", key, "|", tag, "| TTD =", ttd, "| GE_last %.2f" % ge[-1])
        if _stop["v"]: log("stopping after signal"); return
    log("E2 COMPLETE")

if __name__ == "__main__":
    run()
