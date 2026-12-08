"""
Dual-Stream Chromatic-Spatial Attention Network (CS-AttnNet) - Section 2.2 of the proposal.

    Stream A  (chromatic opponency)  : (d a*, d b*, d H)                     3 ch  -> CNN -> tokens
    Stream B  (spatial topology)     : edge-density x3 + Hough maps x3       6 ch  -> CNN -> tokens
    Fusion    (bidirectional, guided cross-attention, `depth` blocks)
    Heads     : character logits (0-9, A-Z, NULL = 37 classes) + auxiliary plate-type logits

Guided cross-attention
----------------------
Standard attention: softmax_j(q_i . k_j / sqrt(d)).  Here two extra terms are added to the logits:

  logit_ij = q_i . k_j / sqrt(d_h)  +  beta_h * log g_j  -  |p_i - p_j|^2 / (2 sigma_h^2)

  * g_j  is a per-key *guidance map* in (0, 1).  In the A->B direction (chromatic queries pool spatial
    values) g is the chromatic-confidence map c_A predicted from Stream A; in the B->A direction
    (spatial queries pool chromatic values) g is a spatial-arrangement reliability map s_B predicted from
    Stream B.  log g_j acts as a learned, per-location attention gate (beta_h >= 0 is learnable, per head).
    -> "chromatic confidence maps guide how spatial features are pooled ... attention weights depend on
       both chromatic opponency confidence and local dot spatial arrangement".
  * The Gaussian term is a learnable locality prior over the token grid (sigma_h per head, initialised from
    2 to 40 tokens), so some heads pool over local dot neighbourhoods and some over the whole plate.

Baselines (RGBBaseline): torchvision ResNet-50 trained on raw RGB, and ViT-B/16 (ImageNet-pretrained
if weights can be downloaded).  They are single-task (character head only), as in the proposal.

This file was written without being able to execute PyTorch in the authoring environment; run
`python train_cs_attnnet.py --smoke` first (forward/backward on random tensors for every model).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from cs_eval_utils import CLASSES, CLASS_TO_IDX, NULL_INDEX  # noqa: F401  (shared 37-way label space)


# --------------------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------------------
class ConvBNAct(nn.Sequential):
    def __init__(self, cin, cout, k=3, s=1):
        super().__init__(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.GELU())


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = ConvBNAct(cin, cout, 3, stride)
        self.c2 = nn.Sequential(nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))
        self.skip = (nn.Identity() if (cin == cout and stride == 1) else
                     nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)))
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.c2(self.c1(x)) + self.skip(x))


class StreamEncoder(nn.Module):
    """Small residual CNN, total stride 16:  (B, C_in, H, W) -> (B, dim, H/16, W/16)."""

    def __init__(self, in_ch: int, dim: int = 128, widths=(32, 64, 96)):
        super().__init__()
        w0, w1, w2 = widths
        self.net = nn.Sequential(
            ConvBNAct(in_ch, w0, 3, 2),          # /2
            ResBlock(w0, w1, 2),                 # /4
            ResBlock(w1, w2, 2),                 # /8
            ResBlock(w2, dim, 2),                # /16
            ResBlock(dim, dim, 1),
        )

    def forward(self, x):
        return self.net(x)


class MapHead(nn.Module):
    """Per-token guidance map in (0, 1) predicted from a feature map: (B, D, h, w) -> (B, 1, h, w)."""

    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim, dim // 4, 1), nn.GELU(), nn.Conv2d(dim // 4, 1, 1))

    def forward(self, x):
        return torch.sigmoid(self.net(x))


def grid_sqdist(h: int, w: int, device) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    p = torch.stack([ys.reshape(-1), xs.reshape(-1)], 1).float()          # (N, 2)
    return torch.cdist(p, p) ** 2                                          # (N, N)


class GuidedCrossAttention(nn.Module):
    """Multi-head cross-attention with a per-key guidance map and a learnable Gaussian locality prior."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.q, self.k, self.v, self.o = (nn.Linear(dim, dim) for _ in range(4))
        self.beta = nn.Parameter(torch.ones(heads))                        # guidance strength per head
        sig = torch.logspace(math.log10(2.0), math.log10(40.0), heads)     # locality radius (tokens) per head
        self.log_sigma = nn.Parameter(sig.log())

    def forward(self, xq, xkv, guide, d2):
        """xq, xkv: (B, N, D);  guide: (B, N) in (0,1) at KEY positions;  d2: (N, N) squared grid distance."""
        B, N, D = xq.shape
        q = self.q(xq).view(B, N, self.h, self.dh).transpose(1, 2)         # (B, h, N, dh)
        k = self.k(xkv).view(B, N, self.h, self.dh).transpose(1, 2)
        v = self.v(xkv).view(B, N, self.h, self.dh).transpose(1, 2)
        logits = q @ k.transpose(-2, -1) / math.sqrt(self.dh)              # (B, h, N, N)
        guide_bias = self.beta.view(1, self.h, 1, 1) * torch.log(guide.clamp_min(1e-4)).view(B, 1, 1, N)
        sigma = self.log_sigma.exp().view(1, self.h, 1, 1)
        local_bias = -d2.view(1, 1, N, N) / (2.0 * sigma ** 2)
        attn = (logits + guide_bias + local_bias).softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.o(out)


class FFN(nn.Module):
    def __init__(self, dim, ratio=2, drop=0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim * ratio), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(dim * ratio, dim))

    def forward(self, x):
        return self.net(x)


class FusionBlock(nn.Module):
    """Bidirectional guided cross-attention between the chromatic (a) and spatial (b) token sets."""

    def __init__(self, dim, heads=4, drop=0.1):
        super().__init__()
        self.na, self.nb = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn_ab = GuidedCrossAttention(dim, heads)    # queries: A, keys/values: B, guide: chromatic confidence
        self.attn_ba = GuidedCrossAttention(dim, heads)    # queries: B, keys/values: A, guide: spatial reliability
        self.fa, self.fb = FFN(dim, 2, drop), FFN(dim, 2, drop)
        self.nfa, self.nfb = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)

    def forward(self, a, b, c_a, s_b, d2):
        an, bn = self.na(a), self.nb(b)
        da = self.attn_ab(an, bn, c_a, d2)
        db = self.attn_ba(bn, an, s_b, d2)
        a = a + self.drop(da)
        b = b + self.drop(db)
        a = a + self.drop(self.fa(self.nfa(a)))
        b = b + self.drop(self.fb(self.nfb(b)))
        return a, b


# --------------------------------------------------------------------------------------
# CS-AttnNet
# --------------------------------------------------------------------------------------
class CSAttnNet(nn.Module):
    def __init__(self, num_classes: int = len(CLASSES), num_types: int = 3, dim: int = 128, heads: int = 4,
                 depth: int = 2, a_ch: int = 3, b_ch: int = 6, drop: float = 0.1, grid: int = 14,
                 ablate: str | None = None):
        super().__init__()
        assert ablate in (None, "no_A", "no_B")
        self.ablate, self.dim, self.grid = ablate, dim, grid
        self.enc_a, self.enc_b = StreamEncoder(a_ch, dim), StreamEncoder(b_ch, dim)
        self.conf_a = MapHead(dim)                                   # chromatic confidence map  c_A
        self.rel_b = MapHead(dim)                                    # spatial-arrangement reliability map  s_B
        self.pos = nn.Parameter(torch.zeros(1, dim, grid, grid))     # learned 2-D positional embedding (shared)
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([FusionBlock(dim, heads, drop) for _ in range(depth)])
        self.merge = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim))
        self.pool_q = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.pool_q, std=0.02)
        self.pool = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head_char = nn.Linear(dim, num_classes)
        self.head_type = nn.Linear(dim, num_types)                   # auxiliary plate-type prediction

    def _pos(self, h, w):
        p = self.pos
        if (h, w) != (self.grid, self.grid):
            p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)
        return p.flatten(2).transpose(1, 2)                          # (1, N, D)

    def forward(self, a, b, return_maps: bool = False):
        """a: (B, 3, H, W) chromatic residuals;  b: (B, 6, H, W) spatial maps.  H, W multiples of 16."""
        if self.ablate == "no_A":
            a = torch.zeros_like(a)
        elif self.ablate == "no_B":
            b = torch.zeros_like(b)
        fa, fb = self.enc_a(a), self.enc_b(b)                        # (B, D, h, w)
        B, D, h, w = fa.shape
        c_a, s_b = self.conf_a(fa), self.rel_b(fb)                   # (B, 1, h, w) each
        pos = self._pos(h, w)
        ta = fa.flatten(2).transpose(1, 2) + pos                     # (B, N, D)
        tb = fb.flatten(2).transpose(1, 2) + pos
        d2 = grid_sqdist(h, w, fa.device)
        cg, sg = c_a.flatten(1), s_b.flatten(1)                      # (B, N)
        for blk in self.blocks:
            ta, tb = blk(ta, tb, cg, sg, d2)
        f = self.merge(torch.cat([ta, tb], dim=-1))                  # (B, N, D)
        pooled, _ = self.pool(self.pool_q.expand(B, -1, -1), f, f)   # learnable-query attention pooling
        z = self.norm(pooled.squeeze(1))
        out = (self.head_char(z), self.head_type(z))
        return out + ((c_a, s_b),) if return_maps else out


# --------------------------------------------------------------------------------------
# Baselines on raw RGB (single task)
# --------------------------------------------------------------------------------------
class RGBBaseline(nn.Module):
    def __init__(self, arch: str, num_classes: int = len(CLASSES), pretrained: bool = True):
        super().__init__()
        import torchvision
        if arch == "resnet50":
            net = torchvision.models.resnet50(weights=None)            # "vanilla ResNet-50 trained directly on raw RGB"
            net.fc = nn.Linear(net.fc.in_features, num_classes)
        elif arch == "vit_b16":
            weights = None
            if pretrained:
                try:
                    weights = torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1
                except Exception:
                    weights = None
            try:
                net = torchvision.models.vit_b_16(weights=weights)     # downloads weights on first use
            except Exception as e:                                       # offline -> random init, loudly
                print(f"[warn] could not load pretrained ViT-B/16 ({e}); using random init")
                net = torchvision.models.vit_b_16(weights=None)
            net.heads.head = nn.Linear(net.heads.head.in_features, num_classes)
        else:
            raise ValueError(arch)
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rgb):                                            # rgb in [0, 1]
        return self.net((rgb - self.mean) / self.std)


MODEL_NAMES = ["cs_attnnet", "cs_attnnet_noA", "cs_attnnet_noB", "resnet50", "vit_b16"]


def build_model(name: str, num_types: int = 3, pretrained: bool = True, grid: int = 14) -> nn.Module:
    if name == "cs_attnnet":
        return CSAttnNet(num_types=num_types, grid=grid)
    if name == "cs_attnnet_noA":
        return CSAttnNet(num_types=num_types, grid=grid, ablate="no_A")
    if name == "cs_attnnet_noB":
        return CSAttnNet(num_types=num_types, grid=grid, ablate="no_B")
    if name in ("resnet50", "vit_b16"):
        return RGBBaseline(name, pretrained=pretrained)
    raise ValueError(f"unknown model {name}")


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
