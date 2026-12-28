"""Validation experiments for the ChatGPT review's theory section (Props 1-4).

Two honest, feasible studies on data we already have:

  run_disentangle_probe  -- does the shared/private split actually separate information?
     Joint reference+pqm4 CondSILA; linear-probe the SHARED vs PRIVATE representation for
     (a) implementation identity and (b) the HW leakage label; report the standardised
     cross-correlation ||Cov(z_s,z_p)||_F and a branch ablation (attack GE using z_s only /
     z_p only / both). Supports the shared-private claim and Prop 1 (no branch invents info).

  run_uncertainty_ge     -- does predictive uncertainty predict attack feasibility?
     Train SILA on reference; split the attack traces by predictive entropy and compute GE on
     the low-entropy vs high-entropy halves; report TTD for each and the correlation between a
     trace's entropy and its contribution toward the correct key. Supports A9 / Prop 3.

Linear probes are tiny torch logistic regressions (no sklearn dependency). CPU-runnable on a
subset for a preliminary; full runs go to Kaggle GPU (kernel exps 'disentangle'/'uncertainty_ge').
"""
import os, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sila_net import SILANet, ce_loss
from sila_train import load_impl, guessing_entropy, ttd_stable, DEV, log
from sila_llm import CondSILA


def _linear_probe(Z, y, nclass, epochs=150, seed=0):
    """Fit a logistic regression Z->y on a train split, return held-out accuracy."""
    torch.manual_seed(seed)
    Z = torch.tensor(np.asarray(Z, np.float32)); y = torch.tensor(np.asarray(y, np.int64))
    n = len(Z); k = int(n * 0.7); perm = torch.randperm(n)
    tr, te = perm[:k], perm[k:]
    Zt, yt, Ze, ye = Z[tr].to(DEV), y[tr].to(DEV), Z[te].to(DEV), y[te].to(DEV)
    clf = nn.Linear(Z.shape[1], nclass).to(DEV)
    opt = torch.optim.Adam(clf.parameters(), 1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        opt.zero_grad(); F.cross_entropy(clf(Zt), yt).backward(); opt.step()
    with torch.no_grad():
        acc = (clf(Ze).argmax(1) == ye).float().mean().item()
    return round(acc, 4)


from sila_net import disentangle_loss


def run_disentangle_probe(ref_root, pqm4_root, seeds=(0,), epochs=25, subset=None,
                          dis_w=0.1, on_update=None):
    """Honest test of the shared/private split: train the SAME joint model with the
    disentanglement loss OFF then ON, and probe what each branch encodes.

    Metrics per setting: ||Cov(z_s,z_p)||_F (redundancy the loss targets), linear-probe
    accuracy for implementation identity from shared vs private, and HW-label probe accuracy
    (reference domain). The mechanism "works" only if L_dis measurably lowers the cross-
    correlation and/or shifts what the branches encode; we report whatever happens.
    """
    ref = load_impl(ref_root, "reference"); pq = load_impl(pqm4_root, "pqm4")
    if subset:
        for d in (ref, pq):
            d["Xtr"] = d["Xtr"][:subset]; d["ytr"] = d["ytr"][:subset]
    nc_by_dom = {"reference": ref["nc"], "pqm4": pq["nc"]}
    pool = [("reference", ref["Xtr"], ref["ytr"]), ("pqm4", pq["Xtr"], pq["ytr"])]
    rows = []
    for s in seeds:
        for use_dis in (False, True):
            torch.manual_seed(s); np.random.seed(s)
            net = CondSILA(nc_by_dom, cond_dim=1, condition=False).to(DEV)
            z0 = torch.zeros(1, 1).to(DEV)
            net(torch.zeros(2, 1, ref["Xtr"].shape[1]).to(DEV), torch.zeros(2, 1).to(DEV), "reference")
            opt = torch.optim.Adam(net.parameters(), 1e-3)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
            batch = 256
            for ep in range(epochs):
                net.train()
                for dom, X, Y in pool:
                    Xt = torch.tensor(X).to(DEV); Yt = torch.tensor(Y).to(DEV)
                    pp = torch.randperm(len(Xt), device=DEV)
                    for i in range(0, len(Xt) - batch + 1, batch):
                        idx = pp[i:i + batch]; xb = Xt[idx].unsqueeze(1)
                        ee = z0.expand(xb.size(0), -1)
                        z_s, z_p = net.parts(xb, ee)
                        logits = net.heads[dom](torch.cat([z_s, z_p], 1))
                        loss = ce_loss(logits, Yt[idx])
                        if use_dis:
                            loss = loss + dis_w * disentangle_loss(z_s, z_p)
                        opt.zero_grad(); loss.backward(); opt.step()
                sch.step()
            # extract reps on a held-out tail slice of each domain
            net.eval(); Zs, Zp, dom_lbl, hw_ref_s, hw_ref_p, hw_ref_y = [], [], [], None, None, None
            with torch.no_grad():
                for di, (dom, X, Y) in enumerate(pool):
                    m = min(4000, len(X)); sl = slice(-m, None)
                    xb = torch.tensor(X[sl]).unsqueeze(1).to(DEV)
                    zs, zp = net.parts(xb, z0.expand(xb.size(0), -1))
                    zs = zs.cpu().numpy(); zp = zp.cpu().numpy()
                    Zs.append(zs); Zp.append(zp); dom_lbl += [di] * xb.size(0)
                    if dom == "reference":
                        hw_ref_s, hw_ref_p, hw_ref_y = zs, zp, Y[sl]
            Zs = np.concatenate(Zs); Zp = np.concatenate(Zp)
            a = (Zs - Zs.mean(0)) / (Zs.std(0) + 1e-6); b = (Zp - Zp.mean(0)) / (Zp.std(0) + 1e-6)
            cov_f = float(np.sqrt(((a.T @ b / len(a)) ** 2).sum()))
            dom_arr = np.asarray(dom_lbl)
            r = dict(seed=s, dis=use_dis, cov_frob=round(cov_f, 3),
                     domid_shared=_linear_probe(Zs, dom_arr, 2, seed=s),
                     domid_private=_linear_probe(Zp, dom_arr, 2, seed=s),
                     hwref_shared=_linear_probe(hw_ref_s, hw_ref_y, ref["nc"], seed=s),
                     hwref_private=_linear_probe(hw_ref_p, hw_ref_y, ref["nc"], seed=s))
            rows.append(r)
            log("  disentangle seed%d dis=%s | ||cov||_F=%.2f | domID s/p=%.3f/%.3f | HWref s/p=%.3f/%.3f"
                % (s, use_dis, cov_f, r["domid_shared"], r["domid_private"],
                   r["hwref_shared"], r["hwref_private"]))
            if on_update: on_update(rows)
    return rows


def run_uncertainty_ge(ref_root, seeds=(0,), epochs=25, subset=None, on_update=None):
    data = load_impl(ref_root, "reference")
    if subset:
        data["Xtr"] = data["Xtr"][:subset]; data["ytr"] = data["ytr"][:subset]
    rows = []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        from sila_train import train_sila
        net, va = train_sila(data, seed=s, epochs=epochs, pool="attn",
                             w=dict(sem=0.1, ssl=0.0, dis=0.05, unc=0.0), verbose=False)
        # predictive entropy per attack trace
        Xat, bat, ta, hwf, nc = data["Xat"], data["bat"], data["ta"], data["hwf"], data["nc"]
        net.eval()
        with torch.no_grad():
            p = np.concatenate([torch.softmax(
                net(torch.tensor(Xat[i:i + 512]).unsqueeze(1).to(DEV)), 1).cpu().numpy()
                for i in range(0, len(Xat), 512)])
        ent = -(p * np.log(p + 1e-12)).sum(1)                 # (Na,)
        order = np.argsort(ent)
        half = len(order) // 2
        lo_idx = order[:half]; hi_idx = order[half:]          # low- vs high-entropy traces
        # GE on each half; `ta` is the TRUE-KEY candidate index (not a trace index), so it is
        # valid for any trace subset.
        def half_ge(idx):
            net.eval(); Na = len(idx); Q = 3329; cand = np.arange(Q)
            b = bat[idx]
            pm = hwf(np.repeat(cand[:, None], Na, 1), np.repeat(b[None, :], Q, 0))
            lp = np.log(p[idx] + 1e-12)
            contrib = lp[np.arange(Na)[None, :], pm]; accs = []; rng = np.random.RandomState(9)
            for _ in range(20):
                pr = rng.permutation(Na); cum = np.cumsum(contrib[:, pr], 1)
                accs.append((cum > cum[ta][None, :]).sum(0))
            return np.mean(accs, 0)
        g_lo = half_ge(lo_idx); g_hi = half_ge(hi_idx)
        rows.append(dict(seed=s, val_acc=round(va, 3),
                         ge_low_entropy=round(float(g_lo[-1]), 2), ttd_low=ttd_stable(g_lo),
                         ge_high_entropy=round(float(g_hi[-1]), 2), ttd_high=ttd_stable(g_hi),
                         mean_entropy=round(float(ent.mean()), 3)))
        log("  uncertainty_ge seed%d | low-ent TTD=%s (GE=%.1f) vs high-ent TTD=%s (GE=%.1f)"
            % (s, rows[-1]["ttd_low"], rows[-1]["ge_low_entropy"],
               rows[-1]["ttd_high"], rows[-1]["ge_high_entropy"]))
        if on_update: on_update(rows)
    return rows


def run_branch_ablation(ref_root, pqm4_root, seeds=(0,), epochs=25, subset=None, dis_w=0.1,
                        on_update=None):
    """Attack GE on the reference target using the shared branch only / private branch only /
    both, from a jointly-trained disentangled model. Complements the probes: shows whether
    either branch alone carries key-recovery information (it should not *create* any; Prop 1)."""
    ref = load_impl(ref_root, "reference"); pq = load_impl(pqm4_root, "pqm4")
    if subset:
        for d in (ref, pq):
            d["Xtr"] = d["Xtr"][:subset]; d["ytr"] = d["ytr"][:subset]
    nc_by_dom = {"reference": ref["nc"], "pqm4": pq["nc"]}
    pool = [("reference", ref["Xtr"], ref["ytr"]), ("pqm4", pq["Xtr"], pq["ytr"])]
    rows = []
    for s in seeds:
        torch.manual_seed(s); np.random.seed(s)
        net = CondSILA(nc_by_dom, cond_dim=1, condition=False).to(DEV)
        z0 = torch.zeros(1, 1).to(DEV)
        net(torch.zeros(2, 1, ref["Xtr"].shape[1]).to(DEV), torch.zeros(2, 1).to(DEV), "reference")
        opt = torch.optim.Adam(net.parameters(), 1e-3)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs)); batch = 256
        for ep in range(epochs):
            net.train()
            for dom, X, Y in pool:
                Xt = torch.tensor(X).to(DEV); Yt = torch.tensor(Y).to(DEV)
                pp = torch.randperm(len(Xt), device=DEV)
                for i in range(0, len(Xt) - batch + 1, batch):
                    idx = pp[i:i + batch]; xb = Xt[idx].unsqueeze(1)
                    ee = z0.expand(xb.size(0), -1)
                    z_s, z_p = net.parts(xb, ee)
                    loss = ce_loss(net.heads[dom](torch.cat([z_s, z_p], 1)), Yt[idx]) \
                        + dis_w * disentangle_loss(z_s, z_p)
                    opt.zero_grad(); loss.backward(); opt.step()
            sch.step()
        # probabilities on the reference attack set under each branch configuration
        net.eval(); Xat, bat, ta, hwf, nc = ref["Xat"], ref["bat"], ref["ta"], ref["hwf"], ref["nc"]
        def probs(mode):
            out = []
            with torch.no_grad():
                for i in range(0, len(Xat), 512):
                    xb = torch.tensor(Xat[i:i + 512]).unsqueeze(1).to(DEV)
                    z_s, z_p = net.parts(xb, z0.expand(xb.size(0), -1))
                    if mode == "shared": z_p = torch.zeros_like(z_p)
                    elif mode == "private": z_s = torch.zeros_like(z_s)
                    out.append(torch.softmax(net.heads["reference"](torch.cat([z_s, z_p], 1)), 1).cpu().numpy())
            return np.concatenate(out)
        def ge(p):
            Na = len(Xat); Q = 3329; cand = np.arange(Q)
            pm = hwf(np.repeat(cand[:, None], Na, 1), np.repeat(bat[None, :], Q, 0))
            lp = np.log(p + 1e-12); contrib = lp[np.arange(Na)[None, :], pm]
            accs = []; rng = np.random.RandomState(9)
            for _ in range(20):
                pr = rng.permutation(Na); cum = np.cumsum(contrib[:, pr], 1)
                accs.append((cum > cum[ta][None, :]).sum(0))
            return np.mean(accs, 0)
        r = {"seed": s}
        for mode in ("both", "shared", "private"):
            g = ge(probs(mode)); r["ge_%s" % mode] = round(float(g[-1]), 2); r["ttd_%s" % mode] = ttd_stable(g)
        rows.append(r)
        log("  branch_ablation seed%d | TTD both=%s shared=%s private=%s"
            % (s, r["ttd_both"], r["ttd_shared"], r["ttd_private"]))
        if on_update: on_update(rows)
    return rows


if __name__ == "__main__":
    torch.manual_seed(0)
    # smoke with random-ish tiny real data path check is done by the preliminary runner.
    print("sila_probes module OK; functions:", [f for f in dir() if f.startswith("run_")])
