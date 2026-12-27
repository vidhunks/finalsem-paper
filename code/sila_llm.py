"""LLM-SILA-Net: LLM/semantics-conditioned extension of SILA-Net (Phase 8).

Branch A (implementation intelligence): an OFFLINE "code-LLM" step reads each
implementation's source / disassembly and emits a STRUCTURED implementation-semantic
descriptor (which intermediate leaks: reduced vs raw product; Montgomery vs Plantard;
dual-MAC; signedness; masking). The descriptor is turned into a fixed per-implementation
embedding e_d. Branch B (physical) is the existing SILA-Net; e_d FiLM-conditions its
temporal encoder (chat 4.3:  g = f(e_d, h); h~ = gamma*h + beta).

HONESTY (baked in; see SILA_PLAN.md Phase 8 and label_verification.md):
  * Only reference + pqm4 (+ masked mkm4) implementations exist -> e_d is ~2-3 FIXED
    vectors. That is a THIN conditioning signal and a reviewer will see it: within a single
    domain a constant gate is trivially absorbed, so conditioning can only help if the
    embedding GEOMETRY transfers to another domain. We therefore test the only honest place
    it could help (joint multi-domain + few-shot target) and report win/tie/loss plainly.
  * The "LLM" text embedding here is a FROZEN, deterministic char-n-gram featuriser of the
    structured descriptor -- NOT a large code-LLM. The genuine LLM role is the structured
    semantic EXTRACTION, which we validate against the verified disassembly ground truth
    (precision/recall/F1). We do not claim an automated code-LLM's extraction accuracy;
    a production system would need that scored independently. Stated as such in the paper.
  * Pre-declared success criterion (NOT tuned on attack GE): the text/LLM conditioning must
    MEASURABLY beat BOTH no-conditioning AND a one-hot domain-ID embedding (and the
    rule-based descriptor) on validation accuracy AND attack TTD, across seeds. Otherwise we
    report it as an explored extension that ties the trivial baseline.

CPU-runnable for smoke / small preliminaries; full multi-seed runs go to Kaggle GPU.
"""
import os, time, json, hashlib, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sila_net import MultiScaleEncoder, _Proj, ce_loss
from sila_train import load_impl, guessing_entropy, ttd_stable, DEV, log, TARGETS


# ----------------------------------------------------------------------------- Branch A
# Verified implementation semantics (ground truth from results/P1_label_verification/).
# Each field is a (value, evidence) the extractor must reproduce from the source/asm.
GROUND_TRUTH = {
    "reference": dict(
        reduction="montgomery", leaking_value="reduced_product", reduced_present="yes",
        product_width=16, multiply="scalar_mul", masked="no",
        evidence="fqmul = a*b*2^-16 mod q; reduced int16 present at leak (reference C build)",
    ),
    "pqm4": dict(
        reduction="plantard", leaking_value="raw_product_hi16", reduced_present="no",
        product_width=32, multiply="smuad_dual_mac", masked="no",
        evidence="smuad/smlad signed dual 16x16 MAC stores full 32-bit UNREDUCED product to "
                 "int32[]; plant_red + pkhtb deferred to a later routine (m4fspeed fastbasemul.S)",
    ),
    "mkm4": dict(
        reduction="masked", leaking_value="share_dependent", reduced_present="na",
        product_width=16, multiply="masked_shares", masked="yes",
        evidence="arithmetic share-split basemul; per-share first-order leakage low; "
                 "secret value recombined across two shares (2nd-order)",
    ),
}

# Natural-language descriptors (the 'code-LLM' structured-semantics text). Authored from the
# actual source/asm; matches GROUND_TRUTH by construction (see honesty note above).
NL_DESCRIPTOR = {
    "reference": (
        "Reference C ML-KEM Kyber-768 basemul. Montgomery reduction fqmul equals a times b "
        "times 2 to the minus 16 modulo q. The reduced 16-bit product is the value present in "
        "the register at the leaking multiply. Signed int16 operands. No masking. Single "
        "coefficient multiply followed immediately by reduction."
    ),
    "pqm4": (
        "pqm4 m4fspeed ML-KEM Kyber-768 basemul on Cortex-M4. The smuad and smlad instructions "
        "perform a signed dual 16 by 16 multiply accumulate and store the full unreduced 32-bit "
        "product into an int32 array. Plantard reduction plant_red and narrowing pkhtb to int16 "
        "are deferred to a later routine. The raw 32-bit product, whose high half leaks, is "
        "present at the leaking store, not the reduced value. Signed int16 operands, a dual MAC "
        "rather than a single product."
    ),
    "mkm4": (
        "mkm4 masked ML-KEM Kyber-768. Arithmetic share-split basemul. Each share carries only "
        "partial secret-dependent information; the secret value is recombined across two shares. "
        "First-order leakage per share is low; a second-order combination of both shares is "
        "required. Signed int16 operands per share."
    ),
}

# categorical vocabularies for the rule-based embedding (one-hot per field, concatenated)
_VOCAB = dict(
    reduction=["montgomery", "plantard", "masked"],
    leaking_value=["reduced_product", "raw_product_hi16", "share_dependent"],
    reduced_present=["yes", "no", "na"],
    product_width=[16, 32],
    multiply=["scalar_mul", "smuad_dual_mac", "masked_shares"],
    masked=["no", "yes"],
)


def extract_semantics(impl):
    """The offline 'code-LLM' extraction step. Returns the structured descriptor.

    Here it returns the authored descriptor (matches the verified ground truth by
    construction). Kept as a function so a real code-LLM could be dropped in and scored.
    """
    d = dict(GROUND_TRUTH[impl]); d["impl"] = impl; d["text"] = NL_DESCRIPTOR[impl]
    return d


def validate_extraction(impls=("reference", "pqm4", "mkm4")):
    """Score extracted structured fields against the verified disassembly ground truth.

    HONEST: because we author the extraction, this measures CONSISTENCY with the verified
    facts (it is ~perfect), NOT an independent LLM's hallucination rate. Reported as such.
    """
    fields = [k for k in _VOCAB]
    tp = tot = 0
    per = {}
    for im in impls:
        ex = extract_semantics(im); gt = GROUND_TRUTH[im]
        ok = sum(int(ex[f] == gt[f]) for f in fields)
        per[im] = ok / len(fields); tp += ok; tot += len(fields)
    return dict(field_accuracy=tp / tot, per_impl=per,
                note="consistency of authored extraction vs verified disassembly; not an "
                     "independent-LLM hallucination measure")


def _onehot_embed(impls):
    n = len(impls)
    return {im: np.eye(n, dtype=np.float32)[i] for i, im in enumerate(impls)}


def _rule_embed(impls):
    """Multi-hot of the structured categorical fields (hand-coded descriptor baseline)."""
    out = {}
    for im in impls:
        d = GROUND_TRUTH[im]; vec = []
        for f, vocab in _VOCAB.items():
            oh = [0.0] * len(vocab); oh[vocab.index(d[f])] = 1.0; vec += oh
        out[im] = np.asarray(vec, np.float32)
    return out


def _text_embed(impls, dim=64):
    """Frozen deterministic char-3-gram hashing embedding of the NL descriptor ('LLM' signal).

    Offline, reproducible, nothing leaves the device. This stands in for a frozen text/code
    encoder; the paper states it is a featuriser, not a large LM.
    """
    out = {}
    for im in impls:
        txt = NL_DESCRIPTOR[im].lower()
        v = np.zeros(dim, np.float32)
        for i in range(len(txt) - 2):
            g = txt[i:i + 3]
            h = int(hashlib.md5(g.encode()).hexdigest(), 16) % dim
            v[h] += 1.0
        n = np.linalg.norm(v) + 1e-8
        out[im] = (v / n).astype(np.float32)
    return out


def build_embeddings(mode, impls):
    """Return {impl: np.float32 vector} for a conditioning mode, plus its dim.

    mode: 'none' (no conditioning), 'onehot', 'rule', 'text'.
    """
    if mode == "none":
        return {im: np.zeros(1, np.float32) for im in impls}, 1
    if mode == "onehot":
        e = _onehot_embed(impls)
    elif mode == "rule":
        e = _rule_embed(impls)
    elif mode == "text":
        e = _text_embed(impls)
    else:
        raise ValueError("unknown conditioning mode %r" % mode)
    return e, len(next(iter(e.values())))


# ----------------------------------------------------------------------------- Branch B + FiLM
class CondSILA(nn.Module):
    """SILA-Net encoder with a FiLM conditioning gate (on the pooled embedding) and
    per-domain classification heads (domains leak different intermediates -> different
    label spaces; a shared head would force C1-incompatible labels together)."""

    def __init__(s, nc_by_dom, cond_dim, d_model=128, d_rep=64, pool="attn", condition=True):
        super().__init__()
        s.enc = MultiScaleEncoder(d_model, pool=pool)
        s.E_s = _Proj(d_model, d_rep)
        s.E_p = _Proj(d_model, d_rep)
        s.condition = condition
        # FiLM: e_d -> (gamma, beta) over the d_model embedding
        s.film = nn.Sequential(nn.Linear(cond_dim, 64), nn.ReLU(), nn.Linear(64, 2 * d_model))
        s.heads = nn.ModuleDict({d: nn.Sequential(nn.Linear(2 * d_rep, 128), nn.ReLU(),
                                                  nn.Linear(128, nc)) for d, nc in nc_by_dom.items()})
        s.d_model = d_model; s.d_rep = d_rep

    def embed(s, x, e_d):
        _, emb = s.enc(x)                       # (B, d_model)
        if s.condition:
            gb = s.film(e_d)                    # (B, 2*d_model)
            gamma, beta = gb[:, :s.d_model], gb[:, s.d_model:]
            emb = (1.0 + gamma) * emb + beta    # FiLM (identity at init)
        z_s = s.E_s(emb); z_p = s.E_p(emb)
        return torch.cat([z_s, z_p], 1)

    def parts(s, x, e_d):
        """Return the shared and private representations separately (for probing)."""
        _, emb = s.enc(x)
        if s.condition:
            gb = s.film(e_d); gamma, beta = gb[:, :s.d_model], gb[:, s.d_model:]
            emb = (1.0 + gamma) * emb + beta
        return s.E_s(emb), s.E_p(emb)

    def forward(s, x, e_d, dom):
        z = s.embed(x, e_d)
        return s.heads[dom](z)


# ----------------------------------------------------------------------------- training / eval
def _ge(net, data, e_vec, dom):
    """Attack guessing entropy for a conditioned model on one domain's attack set."""
    net.eval(); Xat, bat, ta, hwf, nc = data["Xat"], data["bat"], data["ta"], data["hwf"], data["nc"]
    Na = len(bat); Q = 3329; cand = np.arange(Q)
    pm = hwf(np.repeat(cand[:, None], Na, 1), np.repeat(bat[None, :], Q, 0))
    ev = torch.tensor(e_vec).to(DEV)
    with torch.no_grad():
        parts = []
        for i in range(0, Na, 512):
            xb = torch.tensor(Xat[i:i + 512]).unsqueeze(1).to(DEV)
            ee = ev.unsqueeze(0).expand(xb.size(0), -1)
            parts.append(torch.log_softmax(net(xb, ee, dom), 1).cpu().numpy())
    lp = np.concatenate(parts)
    contrib = lp[np.arange(Na)[None, :], pm]; accs = []; rng = np.random.RandomState(9)
    for _ in range(20):
        pr = rng.permutation(Na); cum = np.cumsum(contrib[:, pr], 1)
        accs.append((cum > cum[ta][None, :]).sum(0))
    return np.mean(accs, 0)


def run_llm_cond(ref_root, pqm4_root, modes=("none", "onehot", "rule", "text"),
                 fracs=(0.05, 0.1, 0.25, 1.0), seeds=(0, 1, 2), epochs=25,
                 subset=None, on_update=None):
    """Joint reference+pqm4 training with a per-domain head and FiLM conditioning.

    For each conditioning `mode`, train ONE joint model on reference (full labels) + pqm4
    (`frac` labels), conditioned on the per-implementation embedding, then measure attack
    GE/TTD on BOTH domains. The honest question: does the text/LLM embedding beat none and
    onehot? Same data, same budget, same seeds across modes.
    """
    impls = ["reference", "pqm4"]
    ref = load_impl(ref_root, "reference"); pq = load_impl(pqm4_root, "pqm4")
    if subset:
        for d in (ref, pq):
            d["Xtr"] = d["Xtr"][:subset]; d["ytr"] = d["ytr"][:subset]
    nc_by_dom = {"reference": ref["nc"], "pqm4": pq["nc"]}
    val = validate_extraction(("reference", "pqm4"))
    rows = []
    for mode in modes:
        emb, cdim = build_embeddings(mode, impls)
        for s in seeds:
            for frac in fracs:
                torch.manual_seed(s); np.random.seed(s)
                net = CondSILA(nc_by_dom, cond_dim=cdim, condition=(mode != "none")).to(DEV)
                # lazy-init
                net(torch.zeros(2, 1, ref["Xtr"].shape[1]).to(DEV),
                    torch.zeros(2, cdim).to(DEV), "reference")
                opt = torch.optim.Adam(net.parameters(), 1e-3)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
                # build the mixed training pool: (X, y, dom)
                npq = int(len(pq["Xtr"]) * frac)
                pool = [("reference", ref["Xtr"], ref["ytr"]),
                        ("pqm4", pq["Xtr"][:npq], pq["ytr"][:npq])]
                ev = {im: torch.tensor(emb[im]).to(DEV) for im in impls}
                batch = 256
                for ep in range(epochs):
                    net.train()
                    for dom, X, Y in pool:
                        Xt = torch.tensor(X).to(DEV); Yt = torch.tensor(Y).to(DEV)
                        pp = torch.randperm(len(Xt), device=DEV)
                        for i in range(0, len(Xt) - batch + 1, batch):
                            idx = pp[i:i + batch]
                            xb = Xt[idx].unsqueeze(1)
                            ee = ev[dom].unsqueeze(0).expand(xb.size(0), -1)
                            opt.zero_grad()
                            ce_loss(net(xb, ee, dom), Yt[idx]).backward(); opt.step()
                    sch.step()
                # eval both domains
                for dom, data in (("reference", ref), ("pqm4", pq)):
                    g = _ge(net, data, emb[dom], dom)
                    rows.append(dict(mode=mode, frac=frac, seed=s, eval_domain=dom,
                                     ge_final=round(float(g[-1]), 2), ttd_stable=ttd_stable(g)))
                    log("  llm_cond mode=%s frac=%.2f seed%d eval=%s GE=%.2f TTD=%s"
                        % (mode, frac, s, dom, rows[-1]["ge_final"], rows[-1]["ttd_stable"]))
                    if on_update:
                        on_update(rows)
    return dict(extraction_validation=val, rows=rows)


if __name__ == "__main__":
    # smoke: random data, prove forward/backward + conditioning wiring for every mode.
    torch.manual_seed(0)
    print("extraction validation:", json.dumps(validate_extraction(), indent=0))
    impls = ["reference", "pqm4"]
    for mode in ("none", "onehot", "rule", "text"):
        emb, cdim = build_embeddings(mode, impls)
        net = CondSILA({"reference": 13, "pqm4": 17}, cond_dim=cdim)
        x = torch.randn(8, 1, 700); e = torch.tensor(emb["pqm4"]).unsqueeze(0).expand(8, -1)
        net(torch.zeros(2, 1, 700), torch.zeros(2, cdim), "pqm4")  # lazy
        out = net(x, e, "pqm4"); loss = ce_loss(out, torch.randint(0, 17, (8,))); loss.backward()
        print("mode=%-7s cond_dim=%-2d logits=%s loss=%.3f OK"
              % (mode, cdim, tuple(out.shape), float(loss)))
