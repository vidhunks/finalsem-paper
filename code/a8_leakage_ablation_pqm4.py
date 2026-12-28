"""A8 (pqm4) - Causal leakage-region ablation on the pqm4 target.

Faithful pqm4 counterpart of a8_leakage_ablation.py (reference). The review asks that the
occlusion/causal-attribution test be repeated on pqm4. Same machinery: train one pqm4 CNN,
then at ATTACK time mask (set to the profiling mean = 0 after z-score) (a) the true leakage
window around the pqm4 CPA peak vs (b) an equal-size CONTROL window at a low-CPA location,
and compare GE_final / stable TTD / HW-prediction accuracy.

Honest framing: pqm4 does NOT reach stable rank-1 within budget (the predictor-limited plateau,
A4/A6). The occlusion test therefore asks a weaker but still meaningful question -- does the
partial class discrimination the model DOES achieve on pqm4 depend causally on the identified
leakage region? If masking the CPA-peak window degrades GE (and HW accuracy) while masking an
equal-size control window does not, the attribution is causal even though recovery is incomplete.
Label/classes differ from reference: pqm4 leaks the raw hi16 of the 32-bit product (17 HW classes).
"""
import os, time, json, numpy as np, torch, torch.nn as nn
Q = 3329; _HW = np.array([bin(i).count('1') for i in range(1 << 16)], np.int64)
D = r'G:\final-paper\data\upload_pqm4\reference'
CPA = r'G:\final-paper\finalsem-paper\results\A1_attribution\E3_pqm4_cpa.npy'
OUT = r'G:\final-paper\finalsem-paper\results\A8_ablation_pqm4'; os.makedirs(OUT, exist_ok=True)
SEED = 0; EPOCHS = 30; BATCH = 256; WIDTHS = [40, 80, 160]   # ~1/2/4 % of 4000 samples
NC = 17
log = lambda *a: print('[%s][A8pqm4]' % time.strftime('%H:%M:%S'), *a, flush=True)
def hw_hi16(x, y): return _HW[((x.astype(np.int64) * y.astype(np.int64)) & 0xFFFFFFFF) >> 16 & 0xFFFF]
def blk(ci, co, k): return nn.Sequential(nn.Conv1d(ci, co, k, padding=k // 2), nn.BatchNorm1d(co), nn.ReLU(), nn.AvgPool1d(4))
def build(): return nn.Sequential(blk(1, 16, 11), blk(16, 32, 11), blk(32, 64, 11), blk(64, 64, 11),
                                  nn.Flatten(), nn.LazyLinear(128), nn.ReLU(), nn.Linear(128, NC))
def ttd_stable(g):
    for idx in np.where(g <= 0.5)[0]:
        if (g[idx:] <= 0.5).all(): return int(idx) + 1
    return -1

def ge_curve(net, Xat, bat, pm, true, Na):
    net.eval()
    with torch.no_grad():
        lp = np.concatenate([torch.log_softmax(net(torch.tensor(Xat[i:i + 1024]).unsqueeze(1)), 1).numpy()
                             for i in range(0, Na, 1024)])
    contrib = lp[np.arange(Na)[None, :], pm]
    accs = []; rng = np.random.RandomState(12345)
    for _ in range(20):
        pr = rng.permutation(Na); cum = np.cumsum(contrib[:, pr], 1); accs.append((cum > cum[true][None, :]).sum(0))
    return np.mean(accs, 0), lp

def hw_acc(lp, bat, true):
    pred = lp.argmax(1); lab = hw_hi16(np.full_like(bat, true), bat)
    return float((pred == lab).mean())

def masked_copy(X, idx):
    Y = X.copy(); Y[:, idx] = 0.0; return Y   # 0 == profiling mean after z-score standardisation

def main():
    t0 = time.time()
    Xtr = np.load(D + r'\prof_traces.npy').astype(np.float32); a0 = np.load(D + r'\prof_a0.npy').reshape(-1)
    b0 = np.load(D + r'\prof_b0.npy').reshape(-1); Xat = np.load(D + r'\atk_traces.npy').astype(np.float32)
    bat = np.load(D + r'\atk_b0.npy').reshape(-1); true = int(np.load(D + r'\atk_a0.npy').reshape(-1)[0])
    Ytr = hw_hi16(a0, b0).astype(np.int64)
    mu = Xtr.mean(0, keepdims=True); sd = Xtr.std(0, keepdims=True) + 1e-8
    Xtr = ((Xtr - mu) / sd).astype(np.float32); Xat = ((Xat - mu) / sd).astype(np.float32)
    T = Xtr.shape[1]; Na = len(bat); cand = np.arange(Q)
    pm = hw_hi16(np.repeat(cand[:, None], Na, 1), np.repeat(bat[None, :], Q, 0))
    cpa = np.abs(np.load(CPA)); peak = int(cpa.argmax())
    k = 15; sm = np.convolve(cpa, np.ones(k) / k, mode='same'); mask_far = np.abs(np.arange(T) - peak) >= 300
    ctrl = int(np.where(mask_far)[0][sm[mask_far].argmin()])
    log('T=%d peak=%d (|CPA|=%.3f) control=%d (|CPA|=%.3f) true a0=%d n_prof=%d' % (T, peak, cpa[peak], ctrl, cpa[ctrl], true, len(Ytr)))

    torch.manual_seed(SEED); np.random.seed(SEED)
    net = build(); net(torch.zeros(2, 1, T)); opt = torch.optim.Adam(net.parameters(), 1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS); lf = nn.CrossEntropyLoss()
    Xt = torch.tensor(Xtr); Yt = torch.tensor(Ytr)
    for ep in range(EPOCHS):
        net.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr) - BATCH + 1, BATCH):
            idx = perm[i:i + BATCH]; opt.zero_grad(); lf(net(Xt[idx].unsqueeze(1)), Yt[idx]).backward(); opt.step()
        sch.step()
        if (ep + 1) % 10 == 0: log('epoch %d/%d' % (ep + 1, EPOCHS))

    def eval_mask(name, idx):
        Xm = Xat if idx is None else masked_copy(Xat, idx)
        g, lp = ge_curve(net, Xm, bat, pm, true, Na); ts = ttd_stable(g); acc = hw_acc(lp, bat, true)
        r = {'case': name, 'masked_samples': 0 if idx is None else int(len(idx)),
             'ge_final': round(float(g[-1]), 3), 'ttd_stable': ts, 'hw_acc': round(acc, 4)}
        log('%-22s GE_final=%.3f TTD_stable=%s HW_acc=%.3f' % (name, g[-1], ts, acc)); return r

    rows = [eval_mask('baseline', None)]
    for w in WIDTHS:
        half = w // 2
        li = np.arange(max(0, peak - half), min(T, peak + half))
        ci = np.arange(max(0, ctrl - half), min(T, ctrl + half))
        rows.append(eval_mask('leakage_masked_w%d' % w, li))
        rows.append(eval_mask('control_masked_w%d' % w, ci))

    res = {'experiment': 'A8_leakage_ablation_pqm4', 'target': 'pqm4', 'coefficient': 0, 'true_a0': true,
           'n_profile': int(len(Ytr)), 'n_attack': int(Na), 'trace_len': int(T), 'seed': SEED, 'epochs': EPOCHS,
           'classes': NC, 'cpa_peak_sample': peak, 'control_sample': ctrl, 'widths': WIDTHS, 'results': rows,
           'interpretation': 'pqm4 does not reach stable rank-1 (predictor-limited plateau). The occlusion test '
                             'checks whether the PARTIAL discrimination the model achieves depends causally on the '
                             'CPA-peak leakage region: if masking the peak window degrades GE/HW-accuracy while an '
                             'equal-size low-CPA control window does not, the attribution is causal despite incomplete recovery.',
           'minutes': round((time.time() - t0) / 60, 1)}
    json.dump(res, open(os.path.join(OUT, 'A8_ablation_pqm4.json'), 'w'), indent=2)
    log('DONE (%.1f min)' % res['minutes']); print(json.dumps(res, indent=2))

if __name__ == '__main__': main()
