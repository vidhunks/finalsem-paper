"""SILA-Net - Self-supervised Implementation-aware Leakage Alignment Network.

The methodological core for the Neurocomputing reframe (SILA_PLAN.md, Phases 3-5).
This module defines ONLY the architecture + losses (no training/data here; that lives
in sila_train.py so the transfer-matrix / few-shot / ablation drivers can import it).

Design (6 components from the review):
  1. MultiScaleEncoder   - conv stem + parallel multi-scale (Inception-like) + dilated convs
  2. SharedEncoder  E_s  - common physical-leakage features (cross-implementation)
  3. PrivateEncoder E_p  - implementation-specific leakage features
  4. Semantic contrastive (L_sem) - SupCon aligning ONLY semantically-COMPATIBLE pairs
                           (a compatibility MASK; reduced-product and raw-product are NOT
                           forced into one representation - the whole point of C1)
  5. SSL module          - masked-reconstruction (default) OR contrastive pretraining
                           (compared head-to-head per the review; do not assume they combine)
  6. UncertaintyHead     - calibrated logits; entropy-regularised (L_unc)

Total loss  L = CE + l1*L_sem + l2*L_ssl + l3*L_dis + l4*L_unc
  - every weight selected on VALIDATION, never on attack-set GE (honesty guardrail).
  - every component TOGGLEABLE so the A-F ablation turns pieces on/off.

Honesty note: SILA-Net is a hypothesis. A4/A6/A11 say the pqm4 plateau is likely an
information/SNR bound, so SILA may NOT beat the CNN on pqm4 recovery; the credible win is
label efficiency / warm-start. Report whatever happens; never tune on attack GE.
"""
import torch, torch.nn as nn, torch.nn.functional as F


# ---------------------------------------------------------------- encoders
class _Incep(nn.Module):
    """Multi-scale block: parallel convs with different kernel sizes."""
    def __init__(s, ci, co):
        super().__init__()
        b = co // 3
        s.b1 = nn.Conv1d(ci, b, 9, padding=4)
        s.b2 = nn.Conv1d(ci, b, 19, padding=9)
        s.b3 = nn.Conv1d(ci, co - 2 * b, 39, padding=19)
        s.bn = nn.BatchNorm1d(co); s.r = nn.ReLU()
    def forward(s, x): return s.r(s.bn(torch.cat([s.b1(x), s.b2(x), s.b3(x)], 1)))


class _Dil(nn.Module):
    """Dilated conv block (TCN-style) to grow receptive field cheaply."""
    def __init__(s, ci, co, d, k=7):
        super().__init__(); p = (k - 1) * d // 2
        s.c = nn.Conv1d(ci, co, k, padding=p, dilation=d)
        s.bn = nn.BatchNorm1d(co); s.r = nn.ReLU()
    def forward(s, x): return s.r(s.bn(s.c(x)))


class _AttnPool(nn.Module):
    """Attention pooling over time: learn a weight per time-step and take a weighted sum.

    Side-channel leakage is LOCALISED at the POI; global average pooling dilutes it over the
    whole window. Attention pooling lets the encoder concentrate on the leaky region while
    staying alignment-robust (no hard index). emb = sum_t softmax(score_t) * fmap_t.
    """
    def __init__(s, c):
        super().__init__()
        s.score = nn.Sequential(nn.Conv1d(c, c // 2, 1), nn.ReLU(), nn.Conv1d(c // 2, 1, 1))
    def forward(s, fmap):               # (B,C,L')
        w = torch.softmax(s.score(fmap), dim=-1)   # (B,1,L')
        return (fmap * w).sum(-1)       # (B,C)


class MultiScaleEncoder(nn.Module):
    """x:(B,1,L) -> feature map (B,C,L') and a pooled embedding (B,D).

    pool: 'gap' (global average, v1) or 'attn' (attention pooling, v2 -- position-aware).
    """
    def __init__(s, d_model=128, pool='gap'):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv1d(1, 24, 11, padding=5), nn.BatchNorm1d(24), nn.ReLU(), nn.AvgPool1d(2))
        s.ms = nn.Sequential(_Incep(24, 48), nn.AvgPool1d(2), _Dil(48, 64, 2), _Dil(64, d_model, 4), nn.AvgPool1d(2))
        s.d_model = d_model; s.pool = pool
        s.attn = _AttnPool(d_model) if pool == 'attn' else None
    def forward(s, x):
        fmap = s.ms(s.stem(x))          # (B, d_model, L')
        emb = s.attn(fmap) if s.pool == 'attn' else fmap.mean(-1)   # (B, d_model)
        return fmap, emb


class _Proj(nn.Module):
    def __init__(s, di, do):
        super().__init__(); s.net = nn.Sequential(nn.Linear(di, di), nn.ReLU(), nn.Linear(di, do))
    def forward(s, x): return s.net(x)


# ---------------------------------------------------------------- SILA-Net
class SILANet(nn.Module):
    """Shared-private decomposition with multi-scale encoder + uncertainty head.

    components: set of {'shared','private','ssl'} that are ACTIVE (for the A-F ablation).
    'shared'/'private' always both built; if one is disabled it is zeroed in the head so
    capacity is matched but its gradient path is cut (controlled ablation).
    """
    def __init__(s, n_classes, d_model=128, d_rep=64, components=('shared', 'private', 'ssl'), pool='gap'):
        super().__init__()
        s.enc = MultiScaleEncoder(d_model, pool=pool)
        s.E_s = _Proj(d_model, d_rep)         # shared / common leakage
        s.E_p = _Proj(d_model, d_rep)         # implementation-specific
        s.use_shared = 'shared' in components
        s.use_private = 'private' in components
        s.use_ssl = 'ssl' in components
        s.head = nn.Sequential(nn.Linear(2 * d_rep, 128), nn.ReLU(), nn.Linear(128, n_classes))
        # projection heads for contrastive (shared space)
        s.proj = _Proj(d_rep, d_rep)
        # SSL masked-reconstruction decoder: emb -> short reconstructed patch
        s.ssl_dec = nn.Sequential(nn.Linear(d_model, 256), nn.ReLU(), nn.Linear(256, 64))
        s.d_rep = d_rep
        # learned temperature for calibrated logits (uncertainty)
        s.log_temp = nn.Parameter(torch.zeros(1))

    def encode(s, x):
        fmap, emb = s.enc(x)
        z_s = s.E_s(emb) if s.use_shared else torch.zeros(x.size(0), s.d_rep, device=x.device)
        z_p = s.E_p(emb) if s.use_private else torch.zeros(x.size(0), s.d_rep, device=x.device)
        return fmap, emb, z_s, z_p

    def forward(s, x):
        _, _, z_s, z_p = s.encode(x)
        logits = s.head(torch.cat([z_s, z_p], 1))
        return logits

    def forward_cal(s, x):
        """Temperature-scaled (calibrated) logits for the uncertainty head."""
        return s.forward(x) / s.log_temp.exp().clamp(0.3, 5.0)


# ---------------------------------------------------------------- losses
def ce_loss(logits, y):
    return F.cross_entropy(logits, y)


def semantic_supcon(z, y, domain, compat, temp=0.1):
    """Supervised contrastive that aligns ONLY semantically-compatible pairs.

    z:(B,d) l2-normalised projections; y:(B,) HW label; domain:(B,) impl id.
    compat: callable(di,dj)->bool, whether two domains share leakage semantics.
            Default used by callers: same domain always compatible; cross-domain only
            when the verified intermediate matches (never blind cross-impl alignment).
    A positive pair = same label AND compatible domains. This operationalises C1:
    we never pull reduced-product and raw-product traces together.
    """
    B = z.size(0)
    z = F.normalize(z, dim=1)
    sim = z @ z.t() / temp
    sim = sim - sim.max(1, keepdim=True).values.detach()
    eye = torch.eye(B, dtype=torch.bool, device=z.device)
    # compatibility mask over domains (B,B)
    dom = domain.view(-1, 1)
    comp = compat(dom, dom.t())               # (B,B) bool
    same_y = y.view(-1, 1).eq(y.view(1, -1))
    pos = same_y & comp & ~eye                # positives: same label, compatible, not self
    denom_mask = comp & ~eye                  # candidates: compatible, not self
    exp = sim.exp() * denom_mask
    log_prob = sim - torch.log(exp.sum(1, keepdim=True) + 1e-12)
    npos = pos.sum(1)
    valid = npos > 0
    if valid.sum() == 0:
        return z.new_zeros(())
    loss = -(log_prob * pos).sum(1)[valid] / npos[valid]
    return loss.mean()


def disentangle_loss(z_s, z_p):
    """Decorrelate shared vs private (penalise redundancy). Soft cross-correlation."""
    zs = z_s - z_s.mean(0, keepdim=True)
    zp = z_p - z_p.mean(0, keepdim=True)
    zs = zs / (zs.std(0, keepdim=True) + 1e-6)
    zp = zp / (zp.std(0, keepdim=True) + 1e-6)
    c = (zs.t() @ zp) / zs.size(0)            # (d,d) cross-correlation
    return (c ** 2).mean()


def ssl_masked_recon(model, x, mask_frac=0.2, patch=64):
    """Masked temporal reconstruction SSL: zero a random patch, reconstruct it from emb.

    Returns a scalar loss; uses the model's encoder + ssl_dec. Self-supervised (no labels).
    """
    B, _, L = x.shape
    start = torch.randint(0, max(1, L - patch), (1,)).item()
    xm = x.clone(); xm[:, :, start:start + patch] = 0.0
    _, emb = model.enc(xm)
    pred = model.ssl_dec(emb)                 # (B,64)
    target = x[:, 0, start:start + patch]
    if target.size(1) != pred.size(1):        # guard if L<patch
        m = min(target.size(1), pred.size(1)); pred, target = pred[:, :m], target[:, :m]
    return F.mse_loss(pred, target)


def uncertainty_reg(logits):
    """Confidence penalty: push toward calibrated (not over-confident) predictions.
    Negative mean entropy would sharpen; we ADD a small penalty on low entropy."""
    p = logits.softmax(1)
    ent = -(p * (p + 1e-12).log()).sum(1).mean()
    return -ent    # minimising -entropy == maximising entropy (regularises confidence)


# default semantic-compatibility: same domain only (safe default; callers may pass a
# matrix that also marks verified-compatible cross-impl pairs, e.g. both raw-product).
def same_domain_compat(di, dj):
    return di.eq(dj)


if __name__ == '__main__':
    # smoke test: build, forward, full loss, backward on random data (no real traces needed)
    torch.manual_seed(0)
    B, L, nc = 16, 700, 17
    x = torch.randn(B, 1, L)
    y = torch.randint(0, nc, (B,))
    dom = torch.randint(0, 2, (B,))
    net = SILANet(nc, components=('shared', 'private', 'ssl'))
    net(torch.zeros(2, 1, L))  # lazy-free here but keep parity with a11 pattern
    fmap, emb, z_s, z_p = net.encode(x)
    logits = net(x)
    zc = net.proj(z_s)
    L_ce = ce_loss(logits, y)
    L_sem = semantic_supcon(zc, y, dom, same_domain_compat)
    L_dis = disentangle_loss(z_s, z_p)
    L_ssl = ssl_masked_recon(net, x)
    L_unc = uncertainty_reg(net.forward_cal(x))
    total = L_ce + 0.2 * L_sem + 0.5 * L_ssl + 0.1 * L_dis + 0.05 * L_unc
    vals = [float(v) for v in (L_ce, L_sem, L_dis, L_ssl, L_unc, total)]
    total.backward()
    npar = sum(p.numel() for p in net.parameters())
    print('SILA-Net OK | params=%d | logits=%s | CE=%.3f sem=%.3f dis=%.3f ssl=%.3f unc=%.3f total=%.3f'
          % (npar, tuple(logits.shape), *vals))
