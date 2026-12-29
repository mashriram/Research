"""DEEPA-1B: one set of weights that is (a) a causal LM, (b) a block-diffusion denoiser and (c) a block-bidirectional
encoder, built on the DEEPA backbone (3 sheaf-delta layers : 1 attention layer, see hsnlm/ARCHITECTURE.md).

Layer types
  'd'  DeepaMixer: gated delta-rule matrix memory (beta in [0,2] -> Householder transitions, decay 0.8+0.2*sigmoid,
       fla chunk kernel) + dyadic Householder local mixing (lags 1,2,4,8,16) + output gate. Same math as
       hsnlm/fastmixer_fused.py, generalised to GQA projections (head_dim != dim/heads allowed).
  'a'  Attention: GQA, optional per-head QK RMSNorm, optional sigmoid output gate, RoPE (optionally partial) or ALiBi.
  'g'  Qwen3.5 GatedDeltaNet, exact (short conv + gated delta rule + gated norm). NOT part of DEEPA: it exists only so the
       original Qwen3.5 can run inside this code as the per-layer teacher (transfer stage) and the KD teacher.

Initialisation from Qwen3.5 (the default base): DEEPA is the architecture, Qwen3.5 supplies initial weights. Qwen3.5 is
already a 3:1 delta/attention hybrid, so every GatedDeltaNet becomes a DEEPA 'd' layer initialised from it (projections,
output gate and norm map 1:1; Qwen's short conv is dropped -- DEEPA's dyadic Householder branch does local mixing; beta and
decay are re-parametrised into DEEPA's ranges, beta in [0,2] and decay >= 0.8), and the attention layers get DEEPA's
position encoding (ALiBi by default). The transfer stage then teaches each DEEPA layer to reproduce its Qwen layer.

Unified causal + block diffusion (the "unified encoder")
  A forward pass runs on a Layout: every token is either CLEAN (causal stream, AR mode) or NOISY (masked block,
  diffusion mode). Rules:
    clean token -> sees clean tokens at positions <= its own (exactly an AR LM)
    noisy token -> sees clean tokens before its block start + every noisy token of its own block (bidirectional)
  Attention layers implement this with a flex_attention BlockMask. Delta layers implement it EXACTLY with the stock
  fla kernel: tokens are ordered so that each noisy block sits right after the clean prefix it may see, and noisy
  tokens get beta=0, log-decay=0, i.e. they READ the recurrent state but never WRITE or decay it. Clean outputs are
  therefore bit-for-bit those of the causal model. Noisy tokens add an intra-block bidirectional softmax read over
  their own block (O(bs^2), shares q,k,v), so the delta layers are bidirectional inside a block too.
  Training layout (BD3-LM style, 2T tokens): [N_0, C_0, N_1, C_1, ...]. One pass gives the AR loss on the clean
  stream and the denoising loss on the noisy stream.
  Prediction is shifted (AR-compatible): the token at position p is predicted from the hidden state at p-1. For the
  first token of a block that hidden state is the clean (AR) one, so drafts always start with the exact AR token.
"""
import math, os, json, time, glob, shutil, threading, random, copy
from dataclasses import dataclass, asdict, field
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdr
    HAVE_FLA = True
except Exception:  # CPU / unsupported GPU: exact (slow) PyTorch reference is used instead
    _fla_gdr, HAVE_FLA = None, False
from torch.nn.attention.flex_attention import flex_attention as _flex_eager, create_block_mask
from deepa_mm import build_encoder, media_features, MMStream, mm_config, load_safetensors, hub_config

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ----------------------------------------------------------------------------------------------------------------
# config
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class ModelCfg:
    vocab: int = 151936
    dim: int = 2048
    n_layers: int = 16
    n_heads: int = 16
    n_kv_heads: int = 8
    head_dim: int = 128
    mlp_hidden: int = 6144
    rope_theta: float = 1e6
    rms_eps: float = 1e-6
    qk_norm: bool = True
    attn_bias: bool = False
    tie_embeddings: bool = True
    pattern: str = "ddda" * 4      # d = DEEPA delta layer, a = attention layer (3:1, evenly spread = DEEPA winner)
    posenc: str = "rope"           # rope | alibi (alibi won DEEPA extrapolation tests; rope kept when converting)
    beta_max: float = 2.0          # beta in [0,2]: negative eigenvalues -> parity/state tracking (DEEPA bench #20,#21)
    decay_floor: float = 0.8       # a = floor + (1-floor)*sigmoid(.)  (DEEPA v1 gate)
    decay_bias: float = 3.0        # DEEPA v1 flat init (multiscale init was measured worse, DEEPA_V2_ABLATION.md)
    householder: int = 2
    dyadic_lags: int = 5           # lags 1,2,4,8,16
    gate: str = "silu"             # silu (DEEPA v1) | sig2 (2*sigmoid, zero-init -> identity; used when converting)
    edge_bias: float = 0.0         # dyadic gate bias (-4 when converting so the new branch starts near-silent)
    intra_temp: float = 10.0       # temperature of the intra-block read (q,k are unit vectors)
    mask_id: int = 151669          # absorbing [MASK] token (first unused embedding row: Qwen3 151669, Qwen3.5 248077)
    d_heads_qk: int = 0            # delta layers with their own head layout (Qwen3.5): q/k heads ...
    d_heads_v: int = 0             #   ... value heads (memory heads = max of the two); 0 = attention layout (q: n_heads, k/v: n_kv_heads)
    d_head_dim: int = 0
    attn_gate: bool = False        # sigmoid output gate on attention (Qwen3.5 gated attention)
    rotary_frac: float = 1.0       # RoPE on the first rotary_frac of each head's dims (Qwen3.5: 0.25)
    conv_kernel: int = 4           # 'g' layers only
    teacher_layer: str = "attn"    # what a converted 'd' layer imitates in the transfer stage: attn (Qwen3) | gdn (Qwen3.5)
    grad_ckpt: bool = True
    mm: dict = None                # shared multimodal encoder config (deepa_mm.mm_config); None = text only

    def kinds(self):
        p = self.pattern or "d" * self.n_layers
        assert len(p) == self.n_layers, f"pattern {p!r} has {len(p)} chars, need {self.n_layers}"
        return p

def cfg_from_hf(hf_cfg, **over):
    g = lambda k, d=None: getattr(hf_cfg, k, d)
    hd = g("head_dim") or g("hidden_size") // g("num_attention_heads")
    c = ModelCfg(vocab=g("vocab_size"), dim=g("hidden_size"), n_layers=g("num_hidden_layers"),
                 n_heads=g("num_attention_heads"), n_kv_heads=g("num_key_value_heads", g("num_attention_heads")),
                 head_dim=hd, mlp_hidden=g("intermediate_size"),
                 rope_theta=float(g("rope_theta", None) or (g("rope_parameters", {}) or {}).get("rope_theta", 1e6)),
                 rms_eps=g("rms_norm_eps", 1e-6), qk_norm=("qwen3" in str(g("model_type", ""))),
                 attn_bias=bool(g("attention_bias", False) or g("model_type", "") == "qwen2"),
                 tie_embeddings=bool(g("tie_word_embeddings", False)), pattern="a" * g("num_hidden_layers"))
    for k, v in over.items(): setattr(c, k, v)
    return c

# ----------------------------------------------------------------------------------------------------------------
# layout: which tokens are clean / noisy and who may see whom
# ----------------------------------------------------------------------------------------------------------------
_LAYOUT_CACHE = {}

class Layout:
    """is_clean/pos/start/blk are [N] tensors. Invariant (needed by the delta layers): each noisy block appears in
    the sequence immediately after the last clean token it is allowed to see."""
    def __init__(s, is_clean, pos, start, blk, bs, kind):
        s.is_clean, s.pos, s.start, s.blk, s.bs, s.kind = is_clean, pos, start, blk, bs, kind
        s.N = is_clean.numel()
        s.all_clean = bool(is_clean.all()); s.maxpos = int(pos.max())
        if not s.all_clean:
            s.idx_c = torch.nonzero(is_clean).squeeze(1)
            s.idx_n = torch.nonzero(~is_clean).squeeze(1)
            assert s.idx_n.numel() % bs == 0
            s.inv = torch.argsort(torch.cat([s.idx_c, s.idx_n]))  # cat([clean, noisy])[:, inv] -> original order
            s.clean_f = is_clean.float()
        s._bm = None

    @staticmethod
    def ar(T, device):
        key = ("ar", T, str(device))
        if key not in _LAYOUT_CACHE:
            p = torch.arange(T, device=device)
            _LAYOUT_CACHE[key] = Layout(torch.ones(T, dtype=torch.bool, device=device), p, p, -torch.ones_like(p), 1, "ar")
        return _LAYOUT_CACHE[key]

    @staticmethod
    def train(T, bs, device):
        """2T tokens: [N_0, C_0, N_1, C_1, ...], block size bs."""
        key = ("train", T, bs, str(device))
        if key not in _LAYOUT_CACHE:
            assert T % bs == 0, "sequence length must be a multiple of the block size"
            i = torch.arange(2 * T, device=device)
            b, r = i // (2 * bs), i % (2 * bs)
            is_clean = r >= bs
            pos = b * bs + r % bs
            _LAYOUT_CACHE[key] = Layout(is_clean, pos, b * bs, torch.where(is_clean, -1, b), bs, "train")
        return _LAYOUT_CACHE[key]

    @staticmethod
    def infer(L, bs, device):
        """clean prefix of length L followed by one noisy block (positions L..L+bs-1)."""
        key = ("infer", L, bs, str(device))
        if key not in _LAYOUT_CACHE:
            if len(_LAYOUT_CACHE) > 4096: _LAYOUT_CACHE.clear()
            pos = torch.arange(L + bs, device=device)
            is_clean = pos < L
            _LAYOUT_CACHE[key] = Layout(is_clean, pos, torch.full_like(pos, L), torch.where(is_clean, -1, 0), bs, "infer")
        return _LAYOUT_CACHE[key]

    def mask_mod(s):
        ic, ps, st, bk = s.is_clean, s.pos, s.start, s.blk
        def mm(b, h, q, k):
            qc, kc = ic[q], ic[k]
            clean_rule = qc & kc & (ps[k] <= ps[q])
            noisy_rule = (~qc) & ((kc & (ps[k] < st[q])) | ((~kc) & (bk[k] == bk[q])))
            return clean_rule | noisy_rule
        return mm

    def alibi_mod(s, slopes):  # one closure per layout so compiled flex_attention is not re-traced per layer
        if getattr(s, "_am", None) is None:
            pos = s.pos
            def sm(score, b, h, qi, ki): return score - slopes[h] * (pos[qi] - pos[ki]).abs()
            s._am = sm
        return s._am

    def block_mask(s):
        if s._bm is None:
            s._bm = create_block_mask(s.mask_mod(), None, None, s.N, s.N, device=s.is_clean.device)
        return s._bm

    def dense_mask(s):  # [N,N] bool, for tests
        q = torch.arange(s.N, device=s.pos.device)
        return s.mask_mod()(0, 0, q[:, None], q[None, :])

# ----------------------------------------------------------------------------------------------------------------
# kernels
# ----------------------------------------------------------------------------------------------------------------
_flex_compiled = None
def _flex_kernel_options(dh):
    """Default flex tiles need >100 KB shared memory per block at head_dim 128 (fine on A100/H100). GPUs with
    ~100 KB (L4, RTX 30xx/40xx, sm86/sm89) get smaller tiles."""
    p = torch.cuda.get_device_properties(torch.cuda.current_device())
    smem = getattr(p, "shared_memory_per_block_optin", None) or (164 * 1024 if p.major in (8, 9) and p.minor == 0 else 99 * 1024)
    if smem >= 160 * 1024 or dh <= 64: return None
    return {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_M1": 16, "BLOCK_N1": 32, "BLOCK_M2": 32, "BLOCK_N2": 16}

def flex(q, k, v, L, score_mod=None):
    """Compiled flex_attention while training (fused kernel); eager while sampling (lengths change every call)."""
    global _flex_compiled
    bm = L.block_mask()
    if q.is_cuda and L.kind != "infer":
        if _flex_compiled is None: _flex_compiled = torch.compile(_flex_eager, dynamic=False)
        return _flex_compiled(q, k, v, block_mask=bm, score_mod=score_mod, enable_gqa=True,
                              kernel_options=_flex_kernel_options(q.shape[-1]))
    return _flex_eager(q, k, v, block_mask=bm, score_mod=score_mod, enable_gqa=True)

def gdr_ref(q, k, v, g, beta, scale):
    """Exact gated delta rule (same recurrence as fla.ops.gated_delta_rule.naive): S <- e^g S; S += k beta (v - S^T k)^T;
    o = S^T (q*scale). q,k,v [B,T,H,d], g,beta [B,T,H]."""
    dt = v.dtype; q, k, v, g, beta = [t.float() for t in (q, k, v, g, beta)]
    B, T, H, K = q.shape; S = q.new_zeros(B, H, K, v.shape[-1]); out = []
    for t in range(T):
        S = S * g[:, t].exp()[..., None, None]
        u = beta[:, t, :, None] * (v[:, t] - torch.einsum("bhkv,bhk->bhv", S, k[:, t]))
        S = S + k[:, t, :, :, None] * u[:, :, None, :]
        out.append(torch.einsum("bhkv,bhk->bhv", S, q[:, t] * scale))
    return torch.stack(out, 1).to(dt)

def gdr(q, k, v, g, beta, scale):
    if HAVE_FLA and q.is_cuda:
        dt = v.dtype  # fla wants one uniform dtype (same cast as hsnlm/fastmixer_fused.py)
        o, _ = _fla_gdr(q.to(dt), k.to(dt), v, g=g.to(dt), beta=beta.to(dt), scale=scale)
        return o
    return gdr_ref(q, k, v, g, beta, scale)

def hh_coef(a, G):  # thin Householder product coefficients (hsnlm/fastmixer.py)
    c = []
    for m in range(a.shape[-1]):
        cm = a[..., m]
        for j in range(m): cm = cm - 2 * c[j] * G[:, m, j]
        c.append(cm)
    return torch.stack(c, -1)

# ----------------------------------------------------------------------------------------------------------------
# modules
# ----------------------------------------------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(s, d, eps=1e-6):
        super().__init__(); s.weight = nn.Parameter(torch.ones(d)); s.eps = eps
    def forward(s, x):
        dt = x.dtype; x = x.float()
        return s.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + s.eps)).to(dt)

class MLP(nn.Module):  # SwiGLU (Qwen/Llama naming)
    def __init__(s, c):
        super().__init__()
        s.gate = nn.Linear(c.dim, c.mlp_hidden, bias=False); s.up = nn.Linear(c.dim, c.mlp_hidden, bias=False)
        s.down = nn.Linear(c.mlp_hidden, c.dim, bias=False)
    def forward(s, x): return s.down(F.silu(s.gate(x)) * s.up(x))

def rope_cos_sin(pos, dh, theta, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, dh, 2, device=pos.device, dtype=torch.float32) / dh))
    ang = pos.float()[:, None] * inv[None]
    emb = torch.cat([ang, ang], -1)
    return emb.cos().to(dtype), emb.sin().to(dtype)

def apply_rope(x, cos, sin):  # x [B,H,N,dh] (HF rotate_half convention); partial RoPE when cos is narrower than dh
    r = cos.shape[-1]
    if r < x.shape[-1]: return torch.cat([apply_rope(x[..., :r], cos, sin), x[..., r:]], -1)
    x1, x2 = x.chunk(2, -1)
    return x * cos + torch.cat([-x2, x1], -1) * sin

def alibi_slopes(H, device):
    return torch.tensor([2.0 ** (-8.0 * (i + 1) / H) for i in range(H)], device=device)

class QKV(nn.Module):
    """Shared projection layout for attention and delta layers, so converted weights map 1:1. Head counts default to the
    attention layout (q: n_heads, k/v: n_kv_heads); delta layers initialised from Qwen3.5 pass their own."""
    def __init__(s, c, nq=None, nk=None, nv=None, dh=None, qk_norm=None, bias=None):
        super().__init__()
        s.H, s.Hk, s.Hv, s.dh = nq or c.n_heads, nk or c.n_kv_heads, nv or c.n_kv_heads, dh or c.head_dim
        s.Hkv, s.Hm = s.Hk, max(s.H, s.Hk, s.Hv)
        qk_norm = c.qk_norm if qk_norm is None else qk_norm; bias = c.attn_bias if bias is None else bias
        s.q = nn.Linear(c.dim, s.H * s.dh, bias=bias)
        s.k = nn.Linear(c.dim, s.Hk * s.dh, bias=bias)
        s.v = nn.Linear(c.dim, s.Hv * s.dh, bias=bias)
        s.o = nn.Linear(s.Hm * s.dh, c.dim, bias=False)
        s.qn = RMSNorm(s.dh, c.rms_eps) if qk_norm else None
        s.kn = RMSNorm(s.dh, c.rms_eps) if qk_norm else None
    def qkv(s, x):
        B, N, _ = x.shape
        q = s.q(x).view(B, N, s.H, s.dh); k = s.k(x).view(B, N, s.Hk, s.dh); v = s.v(x).view(B, N, s.Hv, s.dh)
        if s.qn is not None: q, k = s.qn(q), s.kn(k)
        return q, k, v

class Attn(QKV):
    def __init__(s, c):
        super().__init__(c); s.posenc, s.theta = c.posenc, c.rope_theta
        s.rot = int(s.dh * c.rotary_frac) // 2 * 2
        s.ag = nn.Linear(c.dim, s.H * s.dh, bias=False) if c.attn_gate else None   # Qwen3.5 output gate
        if c.posenc == "alibi": s.register_buffer("slopes", alibi_slopes(c.n_heads, "cpu"), persistent=False)
    def forward(s, x, L):
        B, N, _ = x.shape
        q, k, v = [t.transpose(1, 2) for t in s.qkv(x)]           # [B,H,N,dh]
        if s.posenc == "rope":
            cos, sin = rope_cos_sin(L.pos, s.rot, s.theta, q.dtype)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        q, k = q.to(v.dtype), k.to(v.dtype)  # QK-RMSNorm returns fp32 under autocast; attention runs in v's compute dtype
        if L.all_clean and s.posenc == "rope":
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:
            sm = L.alibi_mod(s.slopes) if s.posenc == "alibi" else None
            y = flex(q, k, v, L, sm)
        y = y.transpose(1, 2).reshape(B, N, -1)
        if s.ag is not None: y = y * torch.sigmoid(s.ag(x))
        return s.o(y)

class DeepaMixer(QKV):
    """DEEPA 'd' layer, unified-layout aware (see module docstring)."""
    def __init__(s, c):
        if c.d_heads_qk: super().__init__(c, c.d_heads_qk, c.d_heads_qk, c.d_heads_v, c.d_head_dim, qk_norm=False, bias=False)
        else: super().__init__(c)
        H, dh = s.Hm, s.dh                     # memory heads: q/k/v are repeated up to Hm
        s.beta_max, s.floor = c.beta_max, c.decay_floor
        s.ba = nn.Linear(c.dim, 2 * H)
        s.gx = nn.Linear(c.dim, H * dh, bias=False); s.gate_kind = c.gate
        s.onorm = RMSNorm(dh, c.rms_eps)
        s.offsets = [2 ** i for i in range(c.dyadic_lags)]; s.K, s.M = len(s.offsets), c.householder
        s.edge = nn.Linear(c.dim, s.K * H)
        s.V = nn.Parameter(torch.randn(s.K, s.M, H * dh))
        s.intra_gain = nn.Parameter(torch.zeros(H))
        s.intra_logt = nn.Parameter(torch.full((H,), math.log(c.intra_temp)))
        s._c = c
    def reset_new_params(s):  # called after generic init: DEEPA-specific inits
        c = s._c
        with torch.no_grad():
            s.ba.bias.zero_(); s.ba.bias[s.Hm:] = c.decay_bias
            s.edge.bias.fill_(c.edge_bias)
            s.V.normal_()
            s.intra_gain.zero_(); s.intra_logt.fill_(math.log(c.intra_temp))
            if s.gate_kind == "sig2": s.gx.weight.zero_()
    def _proj(s, x):
        q, k, v = s.qkv(x)
        rep = lambda t, n: t if n == s.Hm else t.repeat_interleave(s.Hm // n, 2)
        q, k, v = rep(q, s.H), rep(k, s.Hk), rep(v, s.Hv)
        q = F.normalize(q.float(), dim=-1).to(v.dtype); k = F.normalize(k.float(), dim=-1).to(v.dtype)
        b, a = s.ba(x).float().unflatten(-1, (2, s.Hm)).unbind(-2)
        return q, k, v, s.beta_max * torch.sigmoid(b), torch.log(s.floor + (1 - s.floor) * torch.sigmoid(a))
    def dyadic(s, v, x):  # v [B,T,H,dh] (clean stream, in position order), x [B,T,D]
        B, T, H, dh = v.shape
        g = torch.sigmoid(s.edge(x).float()).view(B, T, s.K, H)
        V = F.normalize(s.V.float(), dim=-1); G = torch.einsum("kmd,kjd->kmj", V, V)
        vf = v.float().reshape(B, T, H * dh)
        c = hh_coef(torch.einsum("btd,kmd->btkm", vf, V), G)   # [B,T,K,M]
        Vh = V.view(s.K, s.M, H, dh)
        p1 = vf.new_zeros(B, T, H, dh); p2 = vf.new_zeros(B, T, H, dh); vh = vf.view(B, T, H, dh)
        for i, d in enumerate(s.offsets):
            if d >= T: continue
            gs = g[:, :, i, :, None]                                       # [B,T,H,1]
            p1 = p1 + gs * F.pad(vh[:, :T - d], (0, 0, 0, 0, d, 0))
            cs = F.pad(c[:, :T - d, i], (0, 0, d, 0))                      # [B,T,M]
            p2 = p2 + torch.einsum("bthm,mhd->bthd", gs * cs[:, :, None, :], Vh[i])
        return ((p1 - 2 * p2) / s.K ** 0.5).to(v.dtype)
    def gate(s, x):
        z = s.gx(x)
        return F.silu(z) if s.gate_kind == "silu" else 2 * torch.sigmoid(z)
    def forward(s, x, L):
        B, N, _ = x.shape; H, dh = s.Hm, s.dh
        q, k, v, beta, g = s._proj(x)
        if not L.all_clean:  # noisy tokens read the state but never write or decay it
            m = L.clean_f[None, :, None]; beta, g = beta * m, g * m
        o = gdr(q, k, v, g, beta, dh ** -0.5)
        if L.all_clean:
            y = s.onorm(o) + s.dyadic(v, x)
        else:
            ic, inn, bs = L.idx_c, L.idx_n, L.bs
            yc = s.onorm(o[:, ic]) + s.dyadic(v[:, ic], x[:, ic])
            nb = inn.numel() // bs
            blk = lambda t: t[:, inn].view(B, nb, bs, H, dh).permute(0, 1, 3, 2, 4).reshape(B * nb, H, bs, dh)
            qn = blk(q) * s.intra_logt.exp().view(1, H, 1, 1).to(q.dtype)
            ia = F.scaled_dot_product_attention(qn, blk(k), blk(v), scale=1.0)
            ia = ia.view(B, nb, H, bs, dh).permute(0, 1, 3, 2, 4).reshape(B, nb * bs, H, dh)
            yn = s.onorm(o[:, inn]) + s.intra_gain.view(1, 1, H, 1).to(ia.dtype) * ia
            y = torch.cat([yc, yn], 1)[:, L.inv]
        return s.o((y.reshape(B, N, H * dh) * s.gate(x)).to(x.dtype))

GDN_KEYS = ("in_proj_qkv.weight", "in_proj_z.weight", "in_proj_b.weight", "in_proj_a.weight", "conv1d.weight", "dt_bias",
            "A_log", "norm.weight", "out_proj.weight")

class Q35GDN(nn.Module):
    """Exact Qwen3.5 GatedDeltaNet ('g' layers; parameter names = HF's). Teacher/reference only: causal layouts only."""
    def __init__(s, c):
        super().__init__()
        s.hk, s.hv, s.dh = c.d_heads_qk, c.d_heads_v, c.d_head_dim; kd, vd = s.hk * s.dh, s.hv * s.dh
        s.C = 2 * kd + vd; s.K = c.conv_kernel
        s.in_proj_qkv = nn.Linear(c.dim, s.C, bias=False); s.in_proj_z = nn.Linear(c.dim, vd, bias=False)
        s.in_proj_b = nn.Linear(c.dim, s.hv, bias=False); s.in_proj_a = nn.Linear(c.dim, s.hv, bias=False)
        s.conv1d = nn.Conv1d(s.C, s.C, s.K, groups=s.C, padding=s.K - 1, bias=False)
        s.dt_bias = nn.Parameter(torch.ones(s.hv)); s.A_log = nn.Parameter(torch.log(torch.empty(s.hv).uniform_(1, 16)))
        s.norm = RMSNorm(s.dh, c.rms_eps); s.out_proj = nn.Linear(vd, c.dim, bias=False)
    def forward(s, x, L=None):
        assert L is None or L.all_clean, "Qwen GatedDeltaNet layers are teacher-only (causal layout)"
        B, N, _ = x.shape; kd = s.hk * s.dh
        u = s.in_proj_qkv(x).transpose(1, 2)
        u = F.silu(F.conv1d(u.to(s.conv1d.weight.dtype), s.conv1d.weight, None, padding=s.K - 1, groups=s.C)[..., :N]).to(x.dtype)
        q, k, v = u.transpose(1, 2).split([kd, kd, s.hv * s.dh], -1)
        q, k, v = q.reshape(B, N, s.hk, s.dh), k.reshape(B, N, s.hk, s.dh), v.reshape(B, N, s.hv, s.dh)
        if s.hv > s.hk: q, k = q.repeat_interleave(s.hv // s.hk, 2), k.repeat_interleave(s.hv // s.hk, 2)
        l2 = lambda t: (t.float() * torch.rsqrt(t.float().pow(2).sum(-1, keepdim=True) + 1e-6)).to(v.dtype)
        beta = torch.sigmoid(s.in_proj_b(x).float())
        g = -s.A_log.float().exp() * F.softplus(s.in_proj_a(x).float() + s.dt_bias.float())
        o = gdr(l2(q), l2(k), v, g, beta, s.dh ** -0.5)
        z = s.in_proj_z(x).view(B, N, s.hv, s.dh)
        y = (s.norm(o).float() * F.silu(z.float())).to(x.dtype)
        return s.out_proj(y.reshape(B, N, -1))

class Block(nn.Module):
    def __init__(s, c, kind, teacher_attn=False):
        super().__init__(); s.kind = kind
        s.n1 = RMSNorm(c.dim, c.rms_eps); s.n2 = RMSNorm(c.dim, c.rms_eps)
        s.mix = Attn(c) if kind == "a" else Q35GDN(c) if kind == "g" else DeepaMixer(c)
        s.mlp = MLP(c)
        # per-layer teacher for the transfer stage ("teacher_attn" name kept for checkpoint compatibility)
        s.teacher_attn = ((Q35GDN(c) if c.teacher_layer == "gdn" else Attn(c)) if (teacher_attn and kind == "d") else None)
    def forward(s, h, L):
        h = h + s.mix(s.n1(h), L)
        return h + s.mlp(s.n2(h))
    def forward_transfer(s, h, L):
        """Layer transfer: the new DEEPA mixer learns to reproduce the original layer's output (attention for Qwen3,
        GatedDeltaNet for Qwen3.5) on the original model's own hidden states. Returns (next teacher-path hidden, normalised MSE)."""
        xin = s.n1(h)
        with torch.no_grad(): a = s.teacher_attn(xin, L)
        m = s.mix(xin, L)
        loss = (m.float() - a.float()).pow(2).mean() / (a.float().pow(2).mean() + 1e-6)
        with torch.no_grad():
            h = h + a; h = h + s.mlp(s.n2(h))
        return h, loss

class DeepaLM(nn.Module):
    def __init__(s, c: ModelCfg, teacher_attn=False):
        super().__init__(); s.c = c
        s.embed = nn.Embedding(c.vocab, c.dim)
        s.blocks = nn.ModuleList([Block(c, k, teacher_attn) for k in c.kinds()])
        s.norm = RMSNorm(c.dim, c.rms_eps)
        s.lm_head = None if c.tie_embeddings else nn.Linear(c.dim, c.vocab, bias=False)
        s.init_weights()
        s.mm = build_encoder(c.mm, c.dim, load=False) if c.mm else None   # weights come from the checkpoint

    def attach_mm(s, mc):
        """Add the shared multimodal encoder with its pretrained weights (Qwen3.5 vision tower or SigLIP trunk)."""
        s.c.mm = mc; s.mm = build_encoder(mc, s.c.dim, load=True)
        return s

    def init_weights(s):
        std, L = 0.02, s.c.n_layers
        for n, m in s.named_modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=std / math.sqrt(2 * L) if n.endswith((".o", ".down")) else std)
                if m.bias is not None: nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding): nn.init.normal_(m.weight, std=std)
        for m in s.modules():
            if isinstance(m, DeepaMixer): m.reset_new_params()
            if isinstance(m, Q35GDN): nn.init.ones_(m.norm.weight)

    def head_weight(s): return s.embed.weight if s.lm_head is None else s.lm_head.weight

    def hidden(s, idx, L=None, mm_pos=None):
        """mm_pos [B,P,D]: media features by POSITION; placeholder tokens take the feature at their position (so the
        same media appear in both streams of the unified layout)."""
        L = L or Layout.ar(idx.shape[1], idx.device)
        h = s.embed(idx)
        if mm_pos is not None:
            if mm_pos.shape[1] <= L.maxpos: mm_pos = F.pad(mm_pos, (0, 0, 0, L.maxpos + 1 - mm_pos.shape[1]))
            t = s.c.mm["tok"]; is_mm = (idx == t["img_pad"]) | (idx == t["aud_pad"])
            h = torch.where(is_mm[..., None], mm_pos[:, L.pos].to(h.dtype), h)
        for b in s.blocks:
            h = checkpoint(b, h, L, use_reentrant=False) if (s.training and s.c.grad_ckpt and torch.is_grad_enabled()) else b(h, L)
        return s.norm(h)

    def logits(s, idx, L=None, mm_pos=None):
        return F.linear(s.hidden(idx, L, mm_pos), s.head_weight())

    def transfer_loss(s, idx, backward_scale=None):
        """Mean normalised MSE over converted layers. Each layer's input is the (detached) teacher-path hidden
        state, so the per-layer graphs are independent: with backward_scale set, each layer is backpropagated
        immediately and only one layer's activations are ever alive."""
        L = Layout.ar(idx.shape[1], idx.device); h = s.embed(idx).detach(); losses = []
        n = sum(b.teacher_attn is not None for b in s.blocks)
        for b in s.blocks:
            if b.teacher_attn is None:
                with torch.no_grad(): h = b(h, L)
            else:
                h, l = b.forward_transfer(h, L)
                if backward_scale is not None and l.requires_grad: (l * backward_scale / n).backward(); l = l.detach()
                losses.append(l)
        return torch.stack(losses).mean(), [l.item() for l in losses]

    def drop_teacher_attn(s):
        for b in s.blocks: b.teacher_attn = None

    def n_params(s, non_embedding=False):
        n = sum(p.numel() for nm, p in s.named_parameters() if "teacher_attn" not in nm)
        return n - (s.embed.weight.numel() if non_embedding else 0)

# ----------------------------------------------------------------------------------------------------------------
# loading pretrained Qwen2/Qwen3/Llama-family weights (conversion path)
# ----------------------------------------------------------------------------------------------------------------
def load_hf_state(name, dtype=torch.float32):
    from transformers import AutoModelForCausalLM, AutoConfig
    hf_cfg = AutoConfig.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, low_cpu_mem_usage=True)
    sd = {k: v for k, v in m.state_dict().items()}
    del m
    return hf_cfg, sd

def map_hf_state(sd, c, model):
    """HF names -> DeepaLM names. Attention weights initialise both 'a' layers and the q/k/v/o of 'd' layers
    (and the frozen teacher_attn copy used for attention transfer)."""
    out = {}
    pre = "model." if any(k.startswith("model.") for k in sd) else ""
    out["embed.weight"] = sd[pre + "embed_tokens.weight"]
    out["norm.weight"] = sd[pre + "norm.weight"]
    if not c.tie_embeddings: out["lm_head.weight"] = sd["lm_head.weight"]
    for i in range(c.n_layers):
        p = f"{pre}layers.{i}."
        out[f"blocks.{i}.n1.weight"] = sd[p + "input_layernorm.weight"]
        out[f"blocks.{i}.n2.weight"] = sd[p + "post_attention_layernorm.weight"]
        for a, b in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            out[f"blocks.{i}.mlp.{a}.weight"] = sd[p + f"mlp.{b}.weight"]
        targets = [f"blocks.{i}.mix."] + ([f"blocks.{i}.teacher_attn."] if model.blocks[i].teacher_attn is not None else [])
        for t in targets:
            for a in "qkvo":
                out[t + f"{a}.weight"] = sd[p + f"self_attn.{a}_proj.weight"]
                if c.attn_bias and a != "o": out[t + f"{a}.bias"] = sd[p + f"self_attn.{a}_proj.bias"]
            if c.qk_norm:
                out[t + "qn.weight"] = sd[p + "self_attn.q_norm.weight"]; out[t + "kn.weight"] = sd[p + "self_attn.k_norm.weight"]
    return out

def build_from_hf(name, pattern=None, teacher_attn=False, dtype=torch.float32, **over):
    hf_cfg, sd = load_hf_state(name, dtype)
    c = cfg_from_hf(hf_cfg, **over)
    if pattern: c.pattern = pattern
    model = DeepaLM(c, teacher_attn=teacher_attn).to(dtype)
    missing, unexpected = model.load_state_dict(map_hf_state(sd, c, model), strict=False)
    new = ("ba.", "gx.", "onorm.", "edge.", ".V", "intra_")
    bad = [k for k in missing if not any(t in k for t in new)]
    assert not bad and not unexpected, (bad[:5], unexpected[:5])
    return model

# ----------------------------------------------------------------------------------------------------------------
# Qwen3.5 -> DEEPA (default path). Qwen3.5 is a 3:1 GatedDeltaNet/attention hybrid; DEEPA keeps that layer plan and
# replaces every GatedDeltaNet by a DEEPA sheaf-delta layer initialised from it.
# ----------------------------------------------------------------------------------------------------------------
QWEN35_MASK_ID = 248077   # the Qwen3.5 tokenizer has 248,077 tokens (ids 0..248076); embedding rows go to 248,319

def is_qwen35(name):
    try: return str(hub_config(name).get("model_type", "")).startswith("qwen3_5")
    except Exception: return False

def cfg_from_qwen35(tc, tie=None, **over):
    rp = tc.get("rope_parameters") or {}
    assert tc["linear_key_head_dim"] == tc["linear_value_head_dim"] and tc["linear_num_value_heads"] % tc["linear_num_key_heads"] == 0
    c = ModelCfg(vocab=tc["vocab_size"], dim=tc["hidden_size"], n_layers=tc["num_hidden_layers"],
                 n_heads=tc["num_attention_heads"], n_kv_heads=tc["num_key_value_heads"], head_dim=tc["head_dim"],
                 mlp_hidden=tc["intermediate_size"], rope_theta=float(rp.get("rope_theta", tc.get("rope_theta", 1e7))),
                 rms_eps=tc["rms_norm_eps"], qk_norm=True, attn_bias=bool(tc.get("attention_bias", False)),
                 tie_embeddings=bool(tc.get("tie_word_embeddings", tie if tie is not None else True)),
                 attn_gate=bool(tc.get("attn_output_gate", True)),
                 rotary_frac=float(rp.get("partial_rotary_factor", tc.get("partial_rotary_factor", 1.0))),
                 d_heads_qk=tc["linear_num_key_heads"], d_heads_v=tc["linear_num_value_heads"], d_head_dim=tc["linear_key_head_dim"],
                 conv_kernel=tc["linear_conv_kernel_dim"], teacher_layer="gdn", mask_id=QWEN35_MASK_ID,
                 gate="silu", edge_bias=-4.0, posenc="alibi")
    for k, v in over.items(): setattr(c, k, v)
    return c

def deepa_from_gdn(g, c, fold_conv=True):
    """One Qwen3.5 GatedDeltaNet -> DEEPA 'd' layer parameters (names relative to the mixer).
       q,k,v <- in_proj_qkv (the short conv is dropped; its current-token tap is folded into the projection)
       gx    <- in_proj_z   (DEEPA's silu output gate IS Qwen's gated-norm gate), onorm <- norm, o <- out_proj
       beta  : Qwen sigmoid(b) in [0,1] -> DEEPA 2*sigmoid(b - ln2) in [0,2] (equal for small beta)
       decay : Qwen exp(-A*softplus(a+dt)) -> DEEPA 0.8 + 0.2*sigmoid(s*a + c), with value and slope matched at a=0
               (heads that decay faster than DEEPA's 0.8 floor start at the floor; the transfer stage adapts them)
    The dyadic Householder branch starts near-silent (edge bias -4) and the intra-block read at zero."""
    hk, hv, dh = c.d_heads_qk, c.d_heads_v, c.d_head_dim; kd = hk * dh; dt_ = g["in_proj_qkv.weight"].dtype
    W = g["in_proj_qkv.weight"].float()
    if fold_conv: W = W * g["conv1d.weight"].float()[:, 0, -1:]
    A = g["A_log"].float().exp(); dtb = g["dt_bias"].float(); f = c.decay_floor
    d0 = torch.exp(-A * F.softplus(dtb)); slope = -A * torch.sigmoid(dtb) * d0
    u = ((d0.clamp(f + (1 - f) * 0.01, 1 - 1e-4) - f) / (1 - f)).clamp(0.01, 0.99)
    sc = (slope / ((1 - f) * u * (1 - u))).clamp(-8.0, 0.0)
    out = {"q.weight": W[:kd], "k.weight": W[kd:2 * kd], "v.weight": W[2 * kd:], "gx.weight": g["in_proj_z.weight"].float(),
           "o.weight": g["out_proj.weight"].float(), "onorm.weight": g["norm.weight"].float(),
           "ba.weight": torch.cat([g["in_proj_b.weight"].float(), sc[:, None] * g["in_proj_a.weight"].float()]),
           "ba.bias": torch.cat([torch.full((hv,), -math.log(2.0)), torch.log(u / (1 - u))])}
    return {k: v.to(dt_) for k, v in out.items()}

def map_qwen35_state(sd, c, model, fold_conv=True):
    pre = next((p for p in ("model.language_model.", "model.") if any(k.startswith(p + "layers.") for k in sd)), "")
    one = lambda w: 1.0 + w.float()                    # Qwen3.5 RMSNorms are zero-centred: y = norm(x) * (1 + w)
    out = {"embed.weight": sd[pre + "embed_tokens.weight"], "norm.weight": one(sd[pre + "norm.weight"])}
    if not c.tie_embeddings: out["lm_head.weight"] = sd["lm_head.weight"]
    for i, kind in enumerate(c.kinds()):
        p, o = f"{pre}layers.{i}.", f"blocks.{i}."
        out[o + "n1.weight"] = one(sd[p + "input_layernorm.weight"]); out[o + "n2.weight"] = one(sd[p + "post_attention_layernorm.weight"])
        for a, b in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
            out[o + f"mlp.{a}.weight"] = sd[p + f"mlp.{b}.weight"]
        if kind == "a":
            assert p + "self_attn.q_proj.weight" in sd, f"layer {i} is not an attention layer in the checkpoint"
            qw = sd[p + "self_attn.q_proj.weight"]; H, dh = c.n_heads, c.head_dim
            if c.attn_gate:   # q_proj = per head [query | gate]
                qg = qw.view(H, 2 * dh, -1); qw = qg[:, :dh].reshape(H * dh, -1); out[o + "mix.ag.weight"] = qg[:, dh:].reshape(H * dh, -1)
            out[o + "mix.q.weight"] = qw
            for a in "kvo": out[o + f"mix.{a}.weight"] = sd[p + f"self_attn.{a}_proj.weight"]
            out[o + "mix.qn.weight"] = one(sd[p + "self_attn.q_norm.weight"]); out[o + "mix.kn.weight"] = one(sd[p + "self_attn.k_norm.weight"])
        else:
            assert p + "linear_attn.A_log" in sd, f"layer {i} is not a GatedDeltaNet layer in the checkpoint"
            g = {k: sd[p + "linear_attn." + k] for k in GDN_KEYS}
            if kind == "g": out.update({o + "mix." + k: v for k, v in g.items()})
            else:
                out.update({o + "mix." + k: v for k, v in deepa_from_gdn(g, c, fold_conv).items()})
                if model.blocks[i].teacher_attn is not None: out.update({o + "teacher_attn." + k: v for k, v in g.items()})
    return out

def build_from_qwen35_state(tc, sd, pattern=None, teacher=False, dtype=torch.float32, fold_conv=True, tie=None, **over):
    """pattern: None = DEEPA (every GatedDeltaNet -> 'd'); "exact" = the original Qwen3.5 ('g' layers, RoPE)."""
    exact = "".join("g" if t == "linear_attention" else "a" for t in tc["layer_types"])
    if pattern == "exact": over = {"posenc": "rope", **over}
    c = cfg_from_qwen35(tc, tie=tie, **over)
    c.pattern = exact if pattern == "exact" else (pattern or exact.replace("g", "d"))
    assert all((x == "a") == (y == "a") for x, y in zip(c.pattern, exact)), \
        f"pattern {c.pattern} must keep attention exactly where Qwen3.5 has it ({exact})"
    model = DeepaLM(c, teacher_attn=teacher).to(dtype)
    missing, unexpected = model.load_state_dict(map_qwen35_state(sd, c, model, fold_conv), strict=False)
    bad = [k for k in missing if not any(t in k for t in ("edge.", ".V", "intra_"))]
    assert not bad and not unexpected, (bad[:5], unexpected[:5])
    return model

def build_from_qwen35(name, pattern=None, teacher=False, dtype=torch.float32, fold_conv=True, **over):
    cfg = hub_config(name); tc = cfg.get("text_config", cfg)
    sd = load_safetensors(name, ["model.language_model.", "model.layers.", "model.embed_tokens.", "model.norm.", "lm_head."])
    sd = {k: v.to(dtype) for k, v in sd.items()}
    return build_from_qwen35_state(tc, sd, pattern, teacher, dtype, fold_conv, tie=cfg.get("tie_word_embeddings"), **over)

def _gdn_targets(g, m, xin, beta_max, floor):
    """What a DEEPA layer should produce from xin to mimic Qwen layer g: q,k after Qwen's conv+SiLU (per-head unit
    vectors), v after conv+SiLU, and Qwen's beta/decay expressed as DEEPA's pre-activation logits."""
    B, N, _ = xin.shape; kd = g.hk * g.dh
    u = g.in_proj_qkv(xin).transpose(1, 2).float()
    u = F.silu(F.conv1d(u, g.conv1d.weight.float(), None, padding=g.K - 1, groups=g.C)[..., :N]).transpose(1, 2)
    q, k, v = u.split([kd, kd, g.hv * g.dh], -1)
    unit = lambda t: F.normalize(t.reshape(B, N, g.hk, g.dh), dim=-1).reshape(B, N, kd)
    logit = lambda p: torch.log(p) - torch.log1p(-p)
    beta = torch.sigmoid(g.in_proj_b(xin).float())
    dec = torch.exp(-g.A_log.float().exp() * F.softplus(g.in_proj_a(xin).float() + g.dt_bias.float()))
    tb = logit((beta / beta_max).clamp(1e-4, 1 - 1e-4)); ta = logit(((dec - floor) / (1 - floor)).clamp(1e-3, 1 - 1e-3))
    return torch.cat([unit(q), unit(k), v, tb, ta], -1).reshape(B * N, -1)

@torch.no_grad()
def calibrate_from_teacher(model, batches, ridge=1e-2):
    """Data-driven initialisation of every converted 'd' layer from its Qwen3.5 GatedDeltaNet teacher: ridge regression of
    Qwen's post-conv/SiLU q,k,v and of its beta/decay logits on the layer input, over real activations along the teacher
    path. It changes initial WEIGHTS only, never the architecture: DEEPA has no short conv or SiLU on q/k/v (token shift
    was tested and rejected in DEEPA_V2_ABLATION.md), so the best linear map is the closest a DEEPA layer can start.
    Returns the list of calibrated layer indices."""
    acc = {}
    blocks = [(i, b) for i, b in enumerate(model.blocks) if isinstance(b.teacher_attn, Q35GDN)]
    if not blocks: return []
    for x in batches:
        L = Layout.ar(x.shape[1], x.device); h = model.embed(x)
        for i, b in enumerate(model.blocks):
            if not isinstance(b.teacher_attn, Q35GDN): h = b(h, L); continue
            xin = b.n1(h); X = xin.reshape(-1, xin.shape[-1]).float(); X = torch.cat([X, torch.ones_like(X[:, :1])], 1)
            Y = _gdn_targets(b.teacher_attn, b.mix, xin, b.mix.beta_max, b.mix.floor)
            A, Bm = acc.get(i, (0.0, 0.0)); acc[i] = (A + (X.T @ X).double(), Bm + (X.T @ Y).double())
            h = h + b.teacher_attn(xin, L); h = h + b.mlp(b.n2(h))
    for i, b in blocks:
        m = b.mix; A, Bm = acc[i]; D_ = A.shape[0] - 1
        nq, nk = m.q.out_features, m.k.out_features; nqkv = nq + nk + m.v.out_features
        I = torch.eye(D_ + 1, dtype=A.dtype, device=A.device); lam = ridge * A.diagonal()[:D_].mean()
        W0 = torch.linalg.solve(A[:D_, :D_] + lam * I[:D_, :D_], Bm[:D_, :nqkv])         # q,k,v: no bias in DEEPA's projections
        W1 = torch.linalg.solve(A + lam * I, Bm[:, nqkv:])                                # beta/decay logits: with bias
        dt = m.q.weight.dtype
        m.q.weight.copy_(W0[:, :nq].T.to(dt)); m.k.weight.copy_(W0[:, nq:nq + nk].T.to(dt)); m.v.weight.copy_(W0[:, nq + nk:].T.to(dt))
        m.ba.weight.copy_(W1[:D_].T.to(dt)); m.ba.bias.copy_(W1[D_].to(dt))
    return [i for i, _ in blocks]

def build_reference(name, dtype=torch.bfloat16):
    """The ORIGINAL model (exact) as a DeepaLM: the KD teacher. Qwen3.5 -> 'g'/'a' layers with RoPE; Qwen3 -> all attention."""
    if is_qwen35(name): return build_from_qwen35(name, pattern="exact", dtype=dtype, grad_ckpt=False)
    return build_from_hf(name, dtype=dtype, grad_ckpt=False)

def uniform_pattern(n_layers, every=4):
    """'ddda' repeated: attention on every 4th layer, last layer always attention (DEEPA 3:1, evenly spread)."""
    return "".join("a" if (i + 1) % every == 0 or i == n_layers - 1 else "d" for i in range(n_layers))

@torch.no_grad()
def longrange_pattern(model_all_attn, idx, n_attn, min_dist=128):
    """Data-driven alternative: keep attention where the pretrained model actually looks far back
    (attention mass on keys > min_dist tokens away), make the rest delta layers."""
    m = model_all_attn; L = Layout.ar(idx.shape[1], idx.device); h = m.embed(idx); scores = []
    T = idx.shape[1]; dist = torch.arange(T, device=idx.device)[:, None] - torch.arange(T, device=idx.device)[None]
    for b in m.blocks:
        x = b.n1(h); a = b.mix
        q, k, _ = [t.transpose(1, 2) for t in a.qkv(x)]
        cos, sin = rope_cos_sin(L.pos, a.dh, a.theta, q.dtype); q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        k = k.repeat_interleave(a.H // a.Hkv, 1)
        att = (q.float() @ k.float().transpose(-1, -2)) * a.dh ** -0.5
        att = att.masked_fill(dist < 0, float("-inf")).softmax(-1)
        scores.append((att * (dist > min_dist)).sum(-1).mean().item())
        h = b(h, L)
    keep = set(sorted(range(len(scores)), key=lambda i: -scores[i])[:n_attn])
    return "".join("a" if i in keep else "d" for i in range(len(scores))), scores

# ----------------------------------------------------------------------------------------------------------------
# losses (chunked so [tokens x 152k] logits are never all materialised)
# ----------------------------------------------------------------------------------------------------------------
def _loss_chunk(h, W, tgt, w, ht, Wt, kd_T):
    ls = F.linear(h, W).float()
    valid = (tgt >= 0).float()
    nll = torch.logsumexp(ls, -1) - ls.gather(-1, tgt.clamp(min=0)[:, None]).squeeze(-1)
    ce = (nll * valid * w).sum()
    if ht is None: return ce, ce.new_zeros(())
    V = min(W.shape[0], Wt.shape[0])
    with torch.no_grad():
        lt = F.linear(ht, Wt[:V]).float() / kd_T
        lpt = lt.log_softmax(-1)
    lps = (ls[:, :V] / kd_T).log_softmax(-1)
    kl = ((lpt.exp() * (lpt - lps)).sum(-1) * valid * w).sum() * kd_T ** 2
    return ce, kl

def ce_kd(h, W, tgt, w=None, ht=None, Wt=None, kd_T=1.0, chunk=2048):
    """Mean CE and (optional) KL(teacher||student) over valid targets (tgt>=0), optional per-token weights."""
    D = h.shape[-1]; h = h.reshape(-1, D); tgt = tgt.reshape(-1)
    w = torch.ones_like(tgt, dtype=torch.float32) if w is None else w.reshape(-1).float()
    if ht is not None: ht = ht.reshape(-1, ht.shape[-1])
    ce = kl = h.new_zeros((), dtype=torch.float32)
    for i in range(0, h.shape[0], chunk):
        j = i + chunk
        if not (tgt[i:j] >= 0).any(): continue
        c, k = checkpoint(_loss_chunk, h[i:j], W, tgt[i:j], w[i:j], None if ht is None else ht[i:j], Wt, kd_T,
                          use_reentrant=False)
        ce, kl = ce + c, kl + k
    den = (w * (tgt >= 0).float()).sum().clamp(min=1.0)
    return ce / den, kl / den

def mix_loss(ce, kl, kd_w):
    return ce if kd_w <= 0 else (1 - kd_w) * ce + kd_w * kl

# ----------------------------------------------------------------------------------------------------------------
# block diffusion training batch
# ----------------------------------------------------------------------------------------------------------------
def make_bd_batch(x, bs, mask_id, t_lo, t_hi, gen=None, maskable=None, tgt=None):
    """x [B,T+1] -> interleaved [B,2T] input, AR targets, diffusion targets and 1/t weights (clipped schedule,
    BD3-LM: clipping t to [t_lo,t_hi] cuts gradient variance)."""
    B, T1 = x.shape; T = T1 - 1; nb = T // bs; dev = x.device
    inp, tgt_ar = x[:, :T], (x[:, 1:] if tgt is None else tgt)
    t = torch.rand(B, nb, 1, device=dev, generator=gen) * (t_hi - t_lo) + t_lo
    masked = (torch.rand(B, nb, bs, device=dev, generator=gen) < t).view(B, T)
    if maskable is not None: masked = masked & maskable   # e.g. only answer tokens; media placeholders never
    noisy = torch.where(masked, torch.full_like(inp, mask_id), inp)
    seq = torch.stack([noisy.view(B, nb, bs), inp.view(B, nb, bs)], 2).reshape(B, 2 * T)
    nxt_masked = F.pad(masked[:, 1:], (0, 1), value=False)                   # is token p+1 masked?
    same_blk = (torch.arange(T, device=dev) % bs != bs - 1)[None]             # is p+1 in the same block?
    tgt_bd = torch.where(nxt_masked & same_blk, tgt_ar, torch.full_like(tgt_ar, -100))
    w_bd = (1.0 / t).expand(B, nb, bs).reshape(B, T)
    return seq, tgt_ar, tgt_bd, w_bd

def split_streams(h, T, bs):
    B, D = h.shape[0], h.shape[-1]; nb = T // bs
    hv = h.view(B, nb, 2, bs, D)
    return hv[:, :, 1].reshape(B, T, D), hv[:, :, 0].reshape(B, T, D)   # clean, noisy

# ----------------------------------------------------------------------------------------------------------------
# optimizers and schedule
# ----------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def newton_schulz5(G, steps=5):
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16(); tr = X.shape[0] > X.shape[1]
    if tr: X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    return X.T if tr else X

class Muon(torch.optim.Optimizer):
    """Muon for 2-D hidden weights, Moonlight scaling (0.2*sqrt(max dim)) so AdamW learning rates / weight decay
    carry over."""
    def __init__(s, params, lr=1e-3, momentum=0.95, weight_decay=0.1, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, ns_steps=ns_steps))
    @torch.no_grad()
    def step(s):
        for g in s.param_groups:
            for p in g["params"]:
                if p.grad is None: continue
                st = s.state[p]
                if "m" not in st: st["m"] = torch.zeros_like(p)
                m = st["m"]; m.mul_(g["momentum"]).add_(p.grad)
                u = newton_schulz5(p.grad.add(m, alpha=g["momentum"]), g["ns_steps"]).to(p.dtype)
                p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(u, alpha=-g["lr"] * 0.2 * math.sqrt(max(p.shape)))

class MultiOpt:
    def __init__(s, opts): s.opts = opts
    @property
    def param_groups(s): return [g for o in s.opts for g in o.param_groups]
    def step(s):
        for o in s.opts: o.step()
    def zero_grad(s, set_to_none=True):
        for o in s.opts: o.zero_grad(set_to_none=set_to_none)
    def state_dict(s): return [o.state_dict() for o in s.opts]
    def load_state_dict(s, sds):
        for o, sd in zip(s.opts, sds): o.load_state_dict(sd)

def build_optimizer(model, st):
    new_ids = set()
    for b in model.blocks:
        if b.kind == "d": new_ids |= {id(p) for p in b.mix.parameters()}
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        muon_ok = (st["optimizer"] == "muon" and p.ndim == 2 and not n.startswith(("embed", "lm_head"))
                   and not n.endswith(("ba.weight", "edge.weight")))
        decay = p.ndim >= 2 and not n.endswith(".V")
        lr = st["lr"] * (st.get("new_lr_mult", 1.0) if id(p) in new_ids else 1.0)
        for pre, mult in st.get("lr_mult", {}).items():   # first matching prefix wins (list specific prefixes first)
            if n.startswith(pre): lr = st["lr"] * mult; break
        key = ("muon" if muon_ok else "adamw", decay, lr)
        groups.setdefault(key, []).append(p)
    adam, muon = [], []
    for (kind, decay, lr), ps in groups.items():
        g = dict(params=ps, lr=lr, base_lr=lr, weight_decay=st["wd"] if decay else 0.0)
        (muon if kind == "muon" else adam).append(g)
    opts = []
    if adam: opts.append(torch.optim.AdamW(adam, betas=(0.9, 0.95), eps=1e-8, fused=torch.cuda.is_available()))
    if muon: opts.append(Muon(muon))
    return MultiOpt(opts)

def wsd(step, total, warmup, decay_frac, min_frac):
    """Warmup-Stable-Decay: resumable/extendable at any point; the decay (anneal) is the last decay_frac."""
    if step < warmup: return (step + 1) / warmup
    d0 = int(total * (1 - decay_frac))
    if step < d0: return 1.0
    return 1.0 - (1.0 - min_frac) * (step - d0) / max(1, total - d0)

# ----------------------------------------------------------------------------------------------------------------
# data: token shards written by deepa_data.py (uint32, docs separated by EOS)
# ----------------------------------------------------------------------------------------------------------------
class ShardStream:
    """Deterministic, resumable reader. state = (shard, pos). Windows of T+1 tokens, shuffled within each shard
    with a seed derived from (seed, shard). Waits for the producer if it is behind; tells it what was consumed."""
    def __init__(s, data_dir, T, mb, seed=0, state=None, cache_dir="/tmp/deepa_shards", device="cuda"):
        s.dir, s.T, s.mb, s.seed, s.device = data_dir, T, mb, seed, device
        s.cache = cache_dir; os.makedirs(cache_dir, exist_ok=True)
        s.shard, s.pos = 0, 0
        if state:
            s.shard, s.pos = state["shard"], state["pos"]
            if state.get("T") != T: s.shard, s.pos = s.shard + 1, 0   # new stage / new length: start a fresh shard
        s._data = None; s._prefetch = None
        s._open(s.shard)

    def _path(s, i): return os.path.join(s.dir, f"train_{i:06d}.bin")
    def _local(s, i): return os.path.join(s.cache, f"{os.path.basename(s.dir.rstrip('/'))}_{i:06d}.bin")

    def _fetch(s, i):
        src, dst = s._path(i), s._local(i)
        t0 = time.time()
        while not os.path.exists(src):
            if time.time() - t0 > 30 and int(time.time() - t0) % 300 < 5: log(f"waiting for shard {src} (producer behind?)")
            time.sleep(5)
        if not os.path.exists(dst):
            shutil.copyfile(src, dst + ".tmp"); os.replace(dst + ".tmp", dst)

    def _open(s, i):
        if s._prefetch is not None: s._prefetch.join()
        s._fetch(i)
        for f in glob.glob(os.path.join(s.cache, f"{os.path.basename(s.dir.rstrip('/'))}_*.bin")):
            if f != s._local(i) and f != s._local(i + 1): os.remove(f)
        s._data = np.memmap(s._local(i), dtype=np.uint32, mode="r")
        n = (len(s._data) - 1) // s.T
        s._perm = np.random.default_rng(s.seed * 1_000_003 + i).permutation(n)
        s._prefetch = threading.Thread(target=s._fetch, args=(i + 1,), daemon=True); s._prefetch.start()
        try:
            with open(os.path.join(s.dir, "consumed.json.tmp"), "w") as f: json.dump({"shard": i}, f)
            os.replace(os.path.join(s.dir, "consumed.json.tmp"), os.path.join(s.dir, "consumed.json"))
        except OSError: pass

    def next(s):
        out = np.empty((s.mb, s.T + 1), dtype=np.int64)
        for r in range(s.mb):
            if s.pos >= len(s._perm):
                s.shard, s.pos = s.shard + 1, 0; s._open(s.shard)
            w = s._perm[s.pos]; s.pos += 1
            out[r] = s._data[w * s.T: w * s.T + s.T + 1]
        return torch.from_numpy(out).to(s.device, non_blocking=True)

    def state_dict(s): return {"shard": s.shard, "pos": s.pos, "T": s.T}

def val_batches(data_dir, T, mb, n_batches, device):
    d = np.memmap(os.path.join(data_dir, "val.bin"), dtype=np.uint32, mode="r")
    n = min(n_batches * mb, (len(d) - 1) // T)
    x = np.stack([d[i * T: i * T + T + 1].astype(np.int64) for i in range(n)])
    return [torch.from_numpy(x[i:i + mb]).to(device) for i in range(0, n, mb)]

# ----------------------------------------------------------------------------------------------------------------
# checkpoints: fast local save, background copy to Drive, atomic LATEST pointer
# ----------------------------------------------------------------------------------------------------------------
class CkptManager:
    def __init__(s, local_dir, drive_dir=None):
        s.local, s.drive = local_dir, drive_dir; s._th = None
        os.makedirs(local_dir, exist_ok=True)
        if drive_dir: os.makedirs(drive_dir, exist_ok=True)

    @staticmethod
    def _write_json(path, obj):
        with open(path + ".tmp", "w") as f: json.dump(obj, f)
        os.replace(path + ".tmp", path)

    @staticmethod
    def _read_latest(d):
        try:
            with open(os.path.join(d, "LATEST.json")) as f: j = json.load(f)
            return j if os.path.exists(os.path.join(d, j["file"])) else None
        except Exception: return None

    def _prune(s, d, keep_file):
        for f in glob.glob(os.path.join(d, "ckpt_*.pt*")):
            if os.path.basename(f) != keep_file: os.remove(f)

    def save(s, obj, key):
        s.wait()
        fn = f"ckpt_{key[0]:02d}_{key[1]:08d}.pt"; t0 = time.time()
        torch.save(obj, os.path.join(s.local, fn + ".tmp")); os.replace(os.path.join(s.local, fn + ".tmp"), os.path.join(s.local, fn))
        s._write_json(os.path.join(s.local, "LATEST.json"), {"file": fn, "key": list(key), "time": time.time()})
        s._prune(s.local, fn)
        log(f"checkpoint {fn} saved locally in {time.time() - t0:.0f}s" + (" -> copying to Drive in background" if s.drive else ""))
        if s.drive:
            s._th = threading.Thread(target=s._upload, args=(fn, list(key)), daemon=True); s._th.start()

    def _upload(s, fn, key):
        try:
            t0 = time.time()
            shutil.copyfile(os.path.join(s.local, fn), os.path.join(s.drive, fn + ".tmp"))
            os.replace(os.path.join(s.drive, fn + ".tmp"), os.path.join(s.drive, fn))
            s._write_json(os.path.join(s.drive, "LATEST.json"), {"file": fn, "key": key, "time": time.time()})
            s._prune(s.drive, fn)
            log(f"checkpoint {fn} is safe on Drive ({time.time() - t0:.0f}s)")
        except Exception as e:
            log(f"WARNING: Drive copy failed ({e}); the local checkpoint is still valid")

    def wait(s):
        if s._th is not None: s._th.join(); s._th = None

    def latest(s):
        best = None
        for d in (s.local, s.drive):
            if not d: continue
            j = s._read_latest(d)
            if j and (best is None or tuple(j["key"]) > tuple(best[1]["key"])): best = (d, j)
        return None if best is None else os.path.join(best[0], best[1]["file"])

# ----------------------------------------------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------------------------------------------
def compile_parts(model):
    """torch.compile the pure-PyTorch parts (SwiGLU MLPs, dyadic branch); fla/flex kernels stay as they are.
    nn.Module.compile() is in place, so state_dict keys are unchanged."""
    if getattr(model, "_parts_compiled", False): return
    for b in model.blocks:
        b.mlp.compile(dynamic=False)
        if b.kind == "d": b.mix.dyadic = torch.compile(b.mix.dyadic, dynamic=False)
    model._parts_compiled = True

def rng_state():
    return {"torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "np": np.random.get_state(), "py": random.getstate()}

def set_rng_state(r):
    torch.set_rng_state(r["torch"]); np.random.set_state(r["np"]); random.setstate(r["py"])
    if r["cuda"] is not None and torch.cuda.is_available(): torch.cuda.set_rng_state_all(r["cuda"])

class Trainer:
    """Runs a list of stages end to end, resuming from the newest checkpoint (local or Drive) at any step.
    Stage kinds: 'transfer' (layer transfer), 'lm' (AR LM + optional KD), 'unified' (AR + block diffusion
    + optional KD), 'mm' (images/audio + optional block diffusion + text replay). Inits: 'qwen35' (DEEPA from Qwen3.5),
    'convert' (DEEPA from Qwen3 attention), 'scratch'."""
    def __init__(s, run):
        s.R = run; s.dev = "cuda" if torch.cuda.is_available() else "cpu"
        s.ck = CkptManager(run["local_dir"], run.get("drive_dir"))
        os.makedirs(run.get("drive_dir") or run["local_dir"], exist_ok=True)
        s.log_path = os.path.join(run.get("drive_dir") or run["local_dir"], "metrics.jsonl")
        s.teacher, s.teacher_name = None, None

    # -- model construction -----------------------------------------------------------------------------------
    def _fresh_model(s, stage):
        R = s.R
        if R["init"] == "qwen35":   # DEEPA initialised from Qwen3.5 (default)
            pat = R.get("pattern"); pat = None if pat in (None, "uniform", "longrange") else pat
            return build_from_qwen35(R["hf_init"], pattern=pat, teacher=(stage["kind"] == "transfer"),
                                     mask_id=R["mask_id"], **R.get("model_over", {}))
        if R["init"] == "convert":
            pat = R.get("pattern") or None
            if pat in (None, "uniform"):
                from transformers import AutoConfig
                pat = uniform_pattern(AutoConfig.from_pretrained(R["hf_init"]).num_hidden_layers)
            m = build_from_hf(R["hf_init"], pattern=pat, teacher_attn=(stage["kind"] == "transfer"),
                              gate="sig2", edge_bias=-4.0, mask_id=R["mask_id"], **R.get("model_over", {}))
        else:
            c = ModelCfg(**{**R["model_cfg"], "mask_id": R["mask_id"]})
            m = DeepaLM(c)
        return m

    def _model_from_ckpt(s, ck, stage):
        c = ModelCfg(**ck["model_cfg"])
        m = DeepaLM(c, teacher_attn=(stage["kind"] == "transfer"))
        missing, unexpected = m.load_state_dict(ck["model"], strict=False)
        assert all("teacher_attn" in k for k in missing + unexpected), (missing[:5], unexpected[:5])
        return m

    def _teacher(s, name):
        if not name: s.teacher = None; s.teacher_name = None; return None
        if s.teacher_name != name:
            s.teacher = None; torch.cuda.empty_cache()
            log(f"loading teacher {name}")
            t = build_reference(name, dtype=torch.bfloat16).to(s.dev).eval()
            for p in t.parameters(): p.requires_grad_(False)
            s.teacher, s.teacher_name = t, name
        return s.teacher

    # -- per-stage step functions -----------------------------------------------------------------------------
    def _loss(s, model, st, x, accum=1):
        kind = st["kind"]; T = x.shape[1] - 1 if torch.is_tensor(x) else None
        if kind == "transfer":  # backpropagated layer by layer inside transfer_loss
            loss, per = model.transfer_loss(x[:, :T], backward_scale=1.0 / accum if torch.is_grad_enabled() else None)
            return loss.detach(), {"at": loss.item()}
        W = model.head_weight(); teacher = s.teacher; lc = st.get("loss_chunk", 2048)
        if kind == "lm":
            h = model.hidden(x[:, :T])
            ht = teacher.hidden(x[:, :T]) if teacher is not None else None
            ce, kl = ce_kd(h, W, x[:, 1:], None, ht, teacher.head_weight() if teacher is not None else None, st.get("kd_T", 1.0), lc)
            return mix_loss(ce, kl, st.get("kd_w", 0.0)), {"ce": ce.item(), "kl": kl.item()}
        if kind == "unified":
            bs = st["block"]
            seq, tgt_ar, tgt_bd, w_bd = make_bd_batch(x, bs, model.c.mask_id, st["t_lo"], st["t_hi"])
            h = model.hidden(seq, Layout.train(T, bs, x.device))
            hc, hn = split_streams(h, T, bs)
            ht = teacher.hidden(x[:, :T]) if teacher is not None else None
            Wt = teacher.head_weight() if teacher is not None else None
            ce_a, kl_a = ce_kd(hc, W, tgt_ar, None, ht, Wt, st.get("kd_T", 1.0), lc)
            ce_b, kl_b = ce_kd(hn, W, tgt_bd, w_bd, ht, Wt, st.get("kd_T", 1.0), lc)
            kd = st.get("kd_w", 0.0)
            loss = mix_loss(ce_a, kl_a, kd) + st.get("bd_w", 1.0) * mix_loss(ce_b, kl_b, kd)
            return loss, {"ce": ce_a.item(), "ce_bd": ce_b.item(), "kl": kl_a.item()}
        if kind == "mm":
            ids, lab, media = x; T = ids.shape[1] - 1; B = ids.shape[0]
            Fp = media_features(model.mm, media, B, T, ids.device, torch.bfloat16 if ids.is_cuda else torch.float32)
            tgt = torch.where(lab[:, 1:], ids[:, 1:], torch.full_like(ids[:, 1:], -100))
            if st.get("bd_w", 0) > 0:
                bs = st["block"]; inp = ids[:, :T]
                tk = model.c.mm["tok"]; maskable = lab[:, :T] & (inp != tk["img_pad"]) & (inp != tk["aud_pad"])
                seq, tgt_ar, tgt_bd, w_bd = make_bd_batch(ids, bs, model.c.mask_id, st["t_lo"], st["t_hi"], maskable=maskable, tgt=tgt)
                hc, hn = split_streams(model.hidden(seq, Layout.train(T, bs, ids.device), Fp), T, bs)
                ce, _ = ce_kd(hc, W, tgt_ar, chunk=lc); ce_b, _ = ce_kd(hn, W, tgt_bd, w_bd, chunk=lc)
                return ce + st["bd_w"] * ce_b, {"mm_ce": ce.item(), "mm_ce_bd": ce_b.item()}
            ce, _ = ce_kd(model.hidden(ids[:, :T], None, Fp), W, tgt, chunk=lc)
            return ce, {"mm_ce": ce.item()}
        raise ValueError(kind)

    @torch.no_grad()
    def evaluate(s, model, st, vb):
        model.eval(); tot = {}; n = 0
        g = torch.Generator(device=s.dev); g.manual_seed(1234)
        for x in vb:
            with torch.autocast(s.dev, dtype=torch.bfloat16, enabled=s.dev == "cuda"):
                T = x.shape[1] - 1
                h = model.hidden(x[:, :T]); ce, _ = ce_kd(h, model.head_weight(), x[:, 1:])
                r = {"val_ce": ce.item()}
                if st["kind"] == "unified":
                    bs = st["block"]
                    seq, _, tgt_bd, _ = make_bd_batch(x, bs, model.c.mask_id, 0.5, 0.5, gen=g)
                    _, hn = split_streams(model.hidden(seq, Layout.train(T, bs, x.device)), T, bs)
                    r["val_ce_bd@t.5"] = ce_kd(hn, model.head_weight(), tgt_bd)[0].item()
            for k, v in r.items(): tot[k] = tot.get(k, 0) + v
            n += 1
        model.train()
        return {k: v / max(n, 1) for k, v in tot.items()}

    def _log(s, rec):
        with open(s.log_path, "a") as f: f.write(json.dumps(rec) + "\n")

    def _save(s, model, opt, state):
        state["data"] = {**state.get("data", {}), **{k: v.state_dict() for k, v in getattr(s, "_streams", {}).items()}}
        sd = {k: v for k, v in model.state_dict().items()}
        osd = opt.state_dict() if opt else None
        if osd is not None and s.R.get("ckpt_opt_dtype") == "bf16":  # halves checkpoint size; cast back to fp32 on load
            # state_dict() hands out the LIVE per-parameter state dicts: build new ones, never modify them in place
            bf = lambda v: v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() and v.numel() > 1 else v
            osd = [{**o, "state": {pid: {k_: bf(v_) for k_, v_ in pst.items()} for pid, pst in o["state"].items()}} for o in osd]
        s.ck.save({"model": sd, "model_cfg": asdict(model.c), "opt": osd,
                   "state": dict(state), "rng": rng_state()},
                  (state["stage_idx"], state["step"]))

    def _export(s, model, fname):
        """bf16 weights + config, loadable with load_model(); written to Drive so it outlives the VM."""
        path = os.path.join(s.R.get("drive_dir") or s.R["local_dir"], fname)
        torch.save({"model": {k: v.to(torch.bfloat16) for k, v in model.state_dict().items() if "teacher_attn" not in k},
                    "model_cfg": asdict(model.c)}, path + ".tmp")
        os.replace(path + ".tmp", path); log(f"exported {path}")

    def _pause(s, model, opt, state, why):
        """Save a resumable checkpoint, wait until it is on Drive, and export a usable snapshot of the model so far."""
        log(f"{why}: saving and stopping")
        if opt is not None or state["step"] > 0: s._save(model, opt, state)
        s.ck.wait()
        if s.R.get("export_on_stop", True): s._export(model, "model_snapshot.pt")

    # -- main loop --------------------------------------------------------------------------------------------
    def run(s, probe_steps=0, probe_stage=0, stop_after_minutes=None, stop_after_steps=None):
        R, stages, dev = s.R, s.R["stages"], s.dev
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        path = s.ck.latest(); ck = None
        if path and not probe_steps:
            log(f"resuming from {path}"); ck = torch.load(path, map_location="cpu", weights_only=False)
            state = ck["state"]
        else:
            state = {"stage_idx": probe_stage if probe_steps else 0, "step": 0, "tokens": 0, "train_time": 0.0, "data": {}}
            torch.manual_seed(R.get("seed", 0)); np.random.seed(R.get("seed", 0)); random.seed(R.get("seed", 0))
        t_session = time.time(); model = None; fresh = False; s.finished = False
        out_of_time = lambda: stop_after_minutes is not None and time.time() - t_session > 60 * stop_after_minutes
        while state["stage_idx"] < len(stages):
            if model is not None and out_of_time():   # budget ran out at a stage boundary (that state is already saved)
                s._pause(model, None, state, "session time budget reached at a stage boundary"); return model
            st = stages[state["stage_idx"]]
            if model is None:
                fresh = ck is None
                model = s._model_from_ckpt(ck, st) if ck else s._fresh_model(st)
            if st["kind"] != "transfer": model.drop_teacher_attn()
            if st["kind"] == "mm" and model.mm is None: model.attach_mm(mm_config(**R["mm"]))
            model = model.to(dev).train()
            if R.get("compile") and dev == "cuda": compile_parts(model)
            for n_, p in model.named_parameters():
                if "train" in st: p.requires_grad_("teacher_attn" not in n_ and any(n_.startswith(t) for t in st["train"]))
                else: p.requires_grad_(("teacher_attn" not in n_) and (st["kind"] != "transfer" or ".mix." in n_ and model.blocks[int(n_.split(".")[1])].kind == "d"))
            s._teacher(st.get("teacher"))
            T, mb = st["seq"], st["micro_bs"]
            accum = max(1, st["batch_tokens"] // (T * mb)); total = max(1, int(st["tokens"] // (T * mb * accum)))
            opt = build_optimizer(model, st)
            resume_here = ck is not None and ck["state"]["stage_idx"] == state["stage_idx"] and ck["opt"] is not None
            if resume_here:
                opt.load_state_dict(ck["opt"]); set_rng_state(ck["rng"])
            dstate = state.get("data", {})
            shard = lambda mix: ShardStream(os.path.join(R["data_root"], mix), T, mb, R.get("seed", 0), dstate.get(mix),
                                            cache_dir=R.get("cache_dir", "/tmp/deepa_shards"), device=dev)
            if st["kind"] == "mm":
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(R.get("tokenizer", "Qwen/Qwen3-1.7B-Base"))
                mms = dstate.get(st["mix"]); mms = mms if mms and mms.get("T") == T else None
                stream = MMStream(R["mm_mixes"][st["mix"]], tok, model.c.mm, T, mb, mms, device=dev)
                s._streams = {st["mix"]: stream}
                text = shard(st["text_mix"]) if st.get("text_mix") else None
                if text: s._streams[st["text_mix"]] = text
                every = max(1, round(1 / st["text_frac"])) if text and st.get("text_frac") else 0
                vmix = st.get("text_mix")
            else:
                stream = shard(st["mix"]); s._streams = {st["mix"]: stream}; text, every, vmix = None, 0, st["mix"]
            if fresh and st["kind"] == "transfer" and state["step"] == 0 and R.get("calibrate_tokens", 2 ** 17) > 0:
                nb = max(1, R.get("calibrate_tokens", 2 ** 17) // (T * mb))
                cal = [stream.next() [:, :T] for _ in range(nb)]
                # three separate autocast regions: autocast caches bf16 weight copies per region, so a measurement in
                # the same region as the in-place weight update would read the stale copies
                ac = lambda: torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda")
                with ac(), torch.no_grad(): before = model.transfer_loss(cal[-1])[0].item()
                with ac(): done = calibrate_from_teacher(model, cal)
                with ac(), torch.no_grad(): after = model.transfer_loss(cal[-1])[0].item()
                if done: log(f"calibrated {len(done)} DEEPA layers from their Qwen layers on {nb * T * mb} tokens: "
                             f"layer-transfer nMSE {before:.3f} -> {after:.3f}")
                del cal
            fresh = False
            ck = None
            vb = val_batches(os.path.join(R["data_root"], vmix), T, mb, R.get("val_batches", 8), dev) if vmix else []
            ntr = sum(p.numel() for p in model.parameters() if p.requires_grad)
            log(f"stage {state['stage_idx']} '{st['name']}' ({st['kind']}): step {state['step']}/{total}, accum {accum}, "
                f"{T * mb * accum / 1e6:.2f}M tok/step, trainable {ntr / 1e6:.1f}M, teacher={st.get('teacher')}")
            last_ck = time.time(); t_win = time.time(); tok_win = 0; bad = 0
            end = total if not probe_steps else min(total, state["step"] + probe_steps)
            if dev == "cuda": torch.cuda.reset_peak_memory_stats()
            try:
                while state["step"] < end:
                    lr_s = wsd(state["step"], total, st.get("warmup", 100), st.get("decay_frac", 0.2), st.get("min_lr_frac", 0.1))
                    for g in opt.param_groups: g["lr"] = g["base_lr"] * lr_s
                    agg, cnt = {}, {}
                    for mi in range(accum):
                        replay = every and (state["step"] * accum + mi) % every == 0   # text replay against forgetting
                        x = text.next() if replay else stream.next()
                        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                            loss, met = s._loss(model, {**st, "kind": "lm"} if replay else st, x, accum)
                            if replay: met = {"text_ce": met["ce"]}
                        if loss.requires_grad: (loss / accum).backward()
                        for k, v in met.items(): agg[k] = agg.get(k, 0) + v; cnt[k] = cnt.get(k, 0) + 1
                    agg = {k: v / cnt[k] for k, v in agg.items()}
                    gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], st.get("clip", 1.0))
                    if not torch.isfinite(gn):
                        bad += 1; opt.zero_grad(set_to_none=True); log(f"non-finite grad norm, step skipped ({bad})")
                        if bad >= 20: raise RuntimeError("20 consecutive non-finite steps: lower lr or check data")
                        continue
                    bad = 0; opt.step(); opt.zero_grad(set_to_none=True)
                    state["step"] += 1; ntok = T * mb * accum; state["tokens"] += ntok; tok_win += ntok
                    if state["step"] % R.get("log_every", 20) == 0 or probe_steps:
                        if dev == "cuda": torch.cuda.synchronize()
                        dt = time.time() - t_win; state["train_time"] += dt
                        rec = {"stage": st["name"], "step": state["step"], "tokens": state["tokens"], "lr": lr_s,
                               "gn": gn.item(), "tok_s": tok_win / dt, **agg,
                               "mem_gb": torch.cuda.max_memory_allocated() / 1e9 if dev == "cuda" else 0}
                        eta_h = (total - state["step"]) * ntok / rec["tok_s"] / 3600
                        log(f"[{st['name']}] {state['step']}/{total} " + " ".join(f"{k}={v:.4g}" for k, v in agg.items())
                            + f" gn={rec['gn']:.2f} lr={lr_s:.3f} {rec['tok_s'] / 1e3:.1f}k tok/s mem={rec['mem_gb']:.1f}GB eta={eta_h:.1f}h")
                        if not probe_steps: s._log(rec)
                        s.last_rec = {**rec, "total_steps": total, "tok_per_step": ntok}
                        t_win, tok_win = time.time(), 0
                    if not probe_steps and state["step"] % R.get("eval_every", 500) == 0:
                        ev = s.evaluate(model, st, vb); log(f"[{st['name']}] eval {ev}")
                        s._log({"stage": st["name"], "step": state["step"], "tokens": state["tokens"], **ev})
                    if not probe_steps and time.time() - last_ck > 60 * R.get("ckpt_minutes", 30):
                        s._save(model, opt, state); last_ck = time.time()
                    n_session = getattr(s, "_n_session", 0) + 1; s._n_session = n_session
                    if out_of_time() or (stop_after_steps and n_session >= stop_after_steps):
                        s._pause(model, opt, state, "session time budget reached"); return model
            except KeyboardInterrupt:
                log("interrupted: saving checkpoint"); s._save(model, opt, state); s.ck.wait(); raise
            if probe_steps:
                if hasattr(stream, "close"): stream.close()
                log("probe finished (nothing saved)"); return model
            ev = s.evaluate(model, st, vb); log(f"[{st['name']}] final eval {ev}")
            s._log({"stage": st["name"], "step": state["step"], "tokens": state["tokens"], "final": True, **ev})
            state = {**state, "stage_idx": state["stage_idx"] + 1, "step": 0}
            s._save(model, None, state)
            if hasattr(stream, "close"): stream.close()
            if R.get("export_each_stage", True): s._export(model, f"model_after_{st['name']}.pt")
        s.ck.wait(); log("all stages done"); s.finished = not probe_steps
        return model

# ----------------------------------------------------------------------------------------------------------------
# inference: AR, block diffusion, self-speculative (diffusion draft -> AR verify, lossless for greedy)
# (reference implementation: recomputes the prefix each pass; reports passes/token, the hardware-independent speedup)
# ----------------------------------------------------------------------------------------------------------------
def _clean_logits(model, logits):
    logits = logits.float()
    if model.c.mask_id < logits.shape[-1]: logits[..., model.c.mask_id] = -float("inf")
    return logits

@torch.no_grad()
def generate_ar(model, ids, n, eos=None, mm_pos=None):
    x = ids.clone(); passes = 0
    for _ in range(n):
        nxt = _clean_logits(model, model.logits(x, None, mm_pos)[:, -1]).argmax(-1, keepdim=True); passes += 1
        x = torch.cat([x, nxt], 1)
        if eos is not None and (nxt == eos).all(): break
    return x, {"passes": passes, "tokens": x.shape[1] - ids.shape[1]}

@torch.no_grad()
def draft_block(model, x, bs, steps, conf, mm_pos=None):
    """Fill one block by iterative unmasking (confidence-threshold parallel decoding). Returns block, passes."""
    W = model.head_weight(); L = Layout.infer(x.shape[1], bs, x.device); P = x.shape[1]
    blk = torch.full((1, bs), model.c.mask_id, device=x.device, dtype=x.dtype); passes = 0
    for _ in range(max(1, steps)):
        still = blk[0] == model.c.mask_id
        if not still.any(): break
        h = model.hidden(torch.cat([x, blk], 1), L, mm_pos); passes += 1
        hp = torch.cat([h[:, P - 1:P], h[:, P:P + bs - 1]], 1)          # shifted: pos p predicted from p-1
        pr = _clean_logits(model, F.linear(hp, W)).softmax(-1)[0]
        c, tok = pr.max(-1)
        pick = still & (c >= conf)
        if not pick.any(): pick = still & (c == c.masked_fill(~still, -1).max())
        blk[0, pick] = tok[pick]
    still = blk[0] == model.c.mask_id
    if still.any():  # out of steps: commit the remaining argmaxes
        h = model.hidden(torch.cat([x, blk], 1), L, mm_pos); passes += 1
        hp = torch.cat([h[:, P - 1:P], h[:, P:P + bs - 1]], 1)
        blk[0, still] = _clean_logits(model, F.linear(hp, W))[0].argmax(-1)[still]
    return blk, passes

@torch.no_grad()
def generate_blocks(model, ids, n, bs=16, steps=4, conf=0.9, verify=True, eos=None, mm_pos=None):
    """verify=True: draft with diffusion, verify with the AR stream in one pass, keep the longest agreeing prefix
    + the AR correction -> identical output to greedy AR, fewer passes when drafts are good."""
    x = ids.clone(); passes = 0; accepted = []
    while x.shape[1] - ids.shape[1] < n:
        blk, p = draft_block(model, x, bs, steps, conf, mm_pos); passes += p
        if verify:
            ar = _clean_logits(model, model.logits(torch.cat([x, blk], 1), None, mm_pos)[:, x.shape[1] - 1:]).argmax(-1); passes += 1
            ok = (ar[0, :bs] == blk[0]).long().cumprod(0).sum().item()
            new = torch.cat([blk[:, :ok], ar[:, ok:ok + 1]], 1); accepted.append(ok)
        else:
            new = blk
        x = torch.cat([x, new], 1)
        if eos is not None and (new == eos).any(): break
    x = x[:, :ids.shape[1] + n]
    gen = x.shape[1] - ids.shape[1]
    return x, {"passes": passes, "tokens": gen, "tokens_per_pass": gen / max(passes, 1),
               "mean_accepted": float(np.mean(accepted)) if accepted else None}

@torch.no_grad()
def encode(model, ids, bs=None):
    """Unified encoder: block-bidirectional embeddings (one noisy block of unmasked tokens = whole input when bs=None)."""
    T = ids.shape[1]; bs = bs or T
    pad = (-T) % bs
    x = F.pad(ids, (0, pad), value=0)
    seq = torch.stack([x.view(1, -1, bs), x.view(1, -1, bs)], 2).reshape(1, -1)
    h = model.hidden(seq, Layout.train(x.shape[1], bs, ids.device))
    _, hn = split_streams(h, x.shape[1], bs)
    return hn[:, :T]

# ----------------------------------------------------------------------------------------------------------------
# lm-evaluation-harness adapter (AR mode) so the student and a 14B reference are scored identically
# ----------------------------------------------------------------------------------------------------------------
def lm_eval_wrapper(model, tok, device="cuda", batch_size=16, max_len=4096):
    from lm_eval.api.model import LM
    from lm_eval.api.instance import Instance  # noqa: F401
    class DeepaEval(LM):
        def __init__(self):
            super().__init__(); self.m, self.tok = model.eval(), tok; self.eot = tok.eos_token_id
        def _enc(self, s): return self.tok(s, add_special_tokens=False)["input_ids"]
        def _split(self, ctx, cont):
            n = len(ctx) - len(ctx.rstrip())
            if n: cont, ctx = ctx[-n:] + cont, ctx[:-n]
            whole = self._enc(ctx + cont); c = self._enc(ctx) if ctx else []
            ce = whole[len(c):] if whole[:len(c)] == c else self._enc(cont)
            c = c or [self.eot]
            return c, ce
        @torch.no_grad()
        def _score(self, pairs):
            out = [None] * len(pairs)
            order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][0]) - len(pairs[i][1]))
            W = self.m.head_weight()
            for b0 in range(0, len(order), batch_size):
                idx = order[b0:b0 + batch_size]
                seqs = [(pairs[i][0] + pairs[i][1])[-max_len - 1:] for i in idx]
                ncont = [len(pairs[i][1]) for i in idx]
                Lm = max(len(q) for q in seqs) - 1
                x = torch.full((len(seqs), Lm), self.eot, dtype=torch.long)
                for r, q in enumerate(seqs): x[r, :len(q) - 1] = torch.tensor(q[:-1])
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                    h = self.m.hidden(x.to(device))
                for r, (q, nc) in enumerate(zip(seqs, ncont)):
                    hs = h[r, len(q) - 1 - nc: len(q) - 1]
                    lp = _clean_logits(self.m, F.linear(hs, W)).log_softmax(-1)
                    tgt = torch.tensor(q[-nc:], device=device)
                    out[idx[r]] = (lp.gather(-1, tgt[:, None]).sum().item(), bool((lp.argmax(-1) == tgt).all()))
            return out
        def loglikelihood(self, requests):
            return self._score([self._split(*r.args) for r in requests])
        def loglikelihood_rolling(self, requests):
            res = []
            for r in requests:
                ids = self._enc(r.args[0]); tot = 0.0
                for i in range(0, len(ids), max_len):
                    ctx = ids[max(0, i - 1):i] or [self.eot]
                    tot += self._score([(ctx, ids[i:i + max_len])])[0][0]
                res.append(tot)
            return res
        @torch.no_grad()
        def generate_until(self, requests):
            res = []
            for r in requests:
                ctx, kw = r.args; until = kw.get("until", []) or []; mx = kw.get("max_gen_toks", 256)
                x = torch.tensor([self._enc(ctx)[-max_len:]], device=device); out = []
                for _ in range(mx):
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
                        nxt = _clean_logits(self.m, self.m.logits(x)[:, -1]).argmax(-1)
                    if nxt.item() == self.eot: break
                    out.append(nxt.item()); x = torch.cat([x, nxt[:, None]], 1)
                    txt = self.tok.decode(out)
                    if any(u in txt for u in until): break
                txt = self.tok.decode(out)
                for u in until: txt = txt.split(u)[0]
                res.append(txt)
            return res
    return DeepaEval()

def load_model(path, device="cuda", dtype=torch.bfloat16):
    """Load a stage export (model_after_*.pt) or a training checkpoint (ckpt_*.pt) for inference/eval."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = ModelCfg(**ck["model_cfg"]); c.grad_ckpt = False
    m = DeepaLM(c)
    sd = {k: v for k, v in ck["model"].items() if "teacher_attn" not in k}
    m.load_state_dict(sd)
    return m.to(device=device, dtype=dtype).eval()
