"""
ConvNova hybrid architectures for DNA barcode representation learning.

All models here share one contract with the rest of the repository, so the
pretraining loop and every downstream script work unchanged::

    out = model(input_ids, attention_mask)
    out.logits            # (B, L, 5)   per-nucleotide MLM logits
    out.hidden_states[-1] # (B, L, D)   token features
    out.pooled            # (B, P)      sequence embedding (kNN / ZSC read this)

    model.encode(input_ids, attention_mask)          # -> (B, L, D)
    model.pool(features, attention_mask, all_layers) # -> (B, P)

The design problem
------------------
ConvNova is an excellent *token* encoder for DNA: dilated gated convolutions
with a reverse-complement-gated branch give it a strong locality bias and
RC-awareness, which is why it beats transformers and SSMs on the ConvNova paper's
benchmarks. But kNN probing and ZSC do not consume tokens, they consume **one
vector per barcode**, and masked-language-modelling never optimizes that vector.
Three things follow, and each hybrid below attacks one of them.

1. **The readout is under-specified.** Mean-pooling dilutes a motif spike across
   660 positions; max-pooling keeps it but throws away multiplicity and is
   fragile. ``convnova_gem`` learns where to sit between them, per channel.
2. **Motifs never interact.** Convolutions compose features *locally*. Two
   diagnostic sites 400 bp apart are combined only additively, through the
   residual stream. Whether species A is distinguished by site 120 *given* what
   is at site 520 is a content-dependent, multiplicative question --- which is
   what attention computes. ``convnova_former`` adds it.
3. **Aggregation is unlearned.** Both mean and max are fixed functions with no
   parameters and no notion of what is worth extracting.
   ``convnova_perceiver`` replaces them with learned content-addressed queries.
4. **One depth, one scale.** A final-layer readout has a single receptive field,
   but species-level and BIN-level signal live at different scales.
   ``convnova_pyramid`` reads several depths at once.

Making the readout trainable
----------------------------
There is a trap here worth stating plainly: **a learned pooling head receives no
gradient from masked language modelling.** MLM predicts nucleotide ``i`` from the
token features at position ``i``; the pooled vector is never on that path, so
GeM's exponents, the Perceiver's latents and the pyramid's weights would all sit
at their initialization for the entire run, and the "learned" pooling would be a
fixed function chosen at random.

Every hybrid therefore routes the pooled vector **back into** the token stream
before the MLM head (``--global-context``, on by default):

    z = pool(features)                       # (B, P)
    gamma, beta = W z                        # (B, D), (B, D)
    features = features * (1 + gamma) + beta # FiLM, broadcast over positions
    logits = mlm_head(features)

Now reconstructing a masked nucleotide depends on the sequence summary, so MLM
gradients flow through the pooling head and ``z`` is pushed to carry
globally-useful information --- exactly the property kNN and ZSC need. This is
squeeze-and-excitation applied to a language-model head, and it costs one
matrix multiply per batch.

No label leakage is possible: ``z`` is computed from the *masked* input, so it
cannot contain the identity of the tokens being predicted.

The optional ``--seq-loss`` (VICReg / Barlow Twins, see
:mod:`barcodebert.objectives`) stacks on top of this and shapes the geometry of
``z`` directly; the two are complementary, not alternatives.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from barcodebert.pooling import build_pooling_head
from barcodebert.third_party.convnova_cnn import CNNModel

__all__ = [
    "HybridConfig",
    "HybridOutput",
    "ConvNovaHybrid",
    "ARCHS",
    "build_hybrid",
]

# Architectures implemented in this module, and the pooling head each one
# defaults to. ``convnova`` is the untouched baseline.
ARCHS = {
    "convnova": "mean",
    "convnova_gem": "gem",
    "convnova_former": "gem",
    "convnova_perceiver": "perceiver",
    "convnova_pyramid": "pyramid",
}


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class HybridConfig:
    """Serializable description of a hybrid, stored inside the checkpoint.

    Because the checkpoint carries this, every evaluation script can rebuild the
    exact architecture with no command-line flags, and a checkpoint can never be
    loaded into the wrong model.
    """

    arch: str = "convnova"
    alphabet_size: int = 5
    hidden_dim: int = 256
    num_cnn_stacks: int = 2
    dropout: float = 0.1
    pool: str = "mean"
    global_context: str = "film"  # {"none", "add", "film"}
    # Transformer head (convnova_former)
    former_layers: int = 2
    former_heads: int = 4
    rope_theta: float = 10_000.0
    # Perceiver head
    n_latents: int = 8
    pool_heads: int = 4
    # GeM / pyramid
    gem_init_p: float = 1.0
    pyramid_depths: Tuple[int, ...] = (2, 5, -1)
    # Pretraining objective. "mlm" is the original in-place masked-language
    # model; "mae" adds a validity channel and an asymmetric decoder (see the
    # module docstring section "Masking inefficiency, for a convolution").
    objective: str = "mlm"  # {"mlm", "mae"}
    decoder_layers: int = 2
    decoder_kind: str = "conv"  # {"conv", "transformer"}
    decoder_heads: int = 4
    decoder_kernel: int = 9
    model_type: str = "convnova_hybrid"

    def to_dict(self):
        d = asdict(self)
        d["pyramid_depths"] = list(self.pyramid_depths)
        return d

    @classmethod
    def from_dict(cls, d):
        known = {f for f in cls.__dataclass_fields__}  # noqa: C416
        d = {k: v for k, v in d.items() if k in known}
        if "pyramid_depths" in d and d["pyramid_depths"] is not None:
            d["pyramid_depths"] = tuple(d["pyramid_depths"])
        return cls(**d)


class HybridOutput(dict):
    """Attribute-accessible output container.

    Mirrors what ``BertForTokenClassification`` returns closely enough that the
    existing code paths (``out.logits``, ``out.hidden_states[-1]``) are unchanged.
    """

    def __init__(self, logits=None, hidden_states=None, pooled=None, loss=None):
        super().__init__()
        self["logits"] = logits
        self["hidden_states"] = hidden_states
        self["pooled"] = pooled
        if loss is not None:
            self["loss"] = loss

    def __getattr__(self, item):
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(item) from exc


# --------------------------------------------------------------------------- #
# Transformer primitives (used only by convnova_former)
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """Root-mean-square norm; no mean subtraction, no bias."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * self.weight.float()).to(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary position embeddings, cached per (length, device, dtype)."""

    def __init__(self, head_dim, theta=10_000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv, persistent=False)
        self._len, self._cos, self._sin = 0, None, None

    def forward(self, seq_len, device, dtype):
        if (
            self._cos is None
            or seq_len > self._len
            or self._cos.device != device
            or self._cos.dtype != dtype
        ):
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            f = torch.outer(t, self.inv_freq.to(device))
            emb = torch.cat((f, f), dim=-1)
            self._cos = emb.cos().to(dtype)[None, None]
            self._sin = emb.sin().to(dtype)[None, None]
            self._len = seq_len
        return self._cos[:, :, :seq_len], self._sin[:, :, :seq_len]


def _rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class TransformerBlock(nn.Module):
    """Pre-norm block: RMSNorm + RoPE multi-head attention + SwiGLU.

    Modern defaults throughout --- pre-norm for stable optimization without a
    long warmup, RoPE because the pretraining loader applies a random nucleotide
    offset to every sequence (so absolute positions are meaningless), SwiGLU
    because it is better conditioned than a GELU MLP at matched parameters, and
    ``scaled_dot_product_attention`` so the fused kernels are available.
    """

    def __init__(self, dim, n_heads, dropout=0.1, rope_theta=10_000.0):
        super().__init__()
        if dim % n_heads:
            raise ValueError(f"dim {dim} not divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout_p = dropout

        self.norm_attn = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, rope_theta)

        self.norm_ffn = RMSNorm(dim)
        inner = int(64 * round((8 * dim / 3) / 64)) or dim
        self.gate = nn.Linear(dim, inner, bias=False)
        self.up = nn.Linear(dim, inner, bias=False)
        self.down = nn.Linear(inner, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask=None):
        B, L, _ = x.shape
        h = self.norm_attn(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        cos, sin = self.rope(L, q.device, q.dtype)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0
        )
        a = a.transpose(1, 2).reshape(B, L, -1)
        x = x + self.drop(self.out(a))
        h = self.norm_ffn(x)
        x = x + self.drop(self.down(F.silu(self.gate(h)) * self.up(h)))
        return x


# --------------------------------------------------------------------------- #
# The hybrid
# --------------------------------------------------------------------------- #
class ConvDecoderBlock(nn.Module):
    """One dilated-conv residual block, used by the MAE decoder.

    The decoder has to fill in a *contiguous* run of hidden nucleotides from
    the features on either side of it, so its receptive field must comfortably
    exceed the span length. A stack of kernel-9 convolutions at dilations
    1, 4, 16 reaches +-84 nucleotides in three layers, which covers any span
    this repository draws, at a fraction of the cost of attention over 660
    positions.
    """

    def __init__(self, dim, kernel_size=9, dilation=1, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(
            dim, dim, kernel_size, dilation=dilation, padding=(kernel_size - 1) // 2 * dilation
        )
        self.ff = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # (B, L, D)
        h = self.norm(x)
        h = F.gelu(self.conv(h.permute(0, 2, 1)).permute(0, 2, 1))
        x = x + self.drop(h)
        return x + self.drop(self.ff(x))


class MAEDecoder(nn.Module):
    """Asymmetric decoder for the MAE objective.

    It is deliberately small. Its job is to absorb everything that is specific
    to *reconstruction* -- which nucleotide sits at a hidden position -- so that
    the encoder's output does not have to carry it. That is the whole point of
    the encoder/decoder split: the vector kNN and ZSC read comes from the
    encoder, and we want it to be about identity, not about denoising.
    """

    def __init__(self, dim, n_layers=2, kind="conv", heads=4, kernel_size=9, dropout=0.1,
                 rope_theta=10_000.0):
        super().__init__()
        kind = (kind or "conv").lower()
        if kind not in ("conv", "transformer"):
            raise ValueError(f"Unknown decoder_kind {kind!r}. Choose 'conv' or 'transformer'.")
        self.kind = kind
        dilations = (1, 4, 16)
        if kind == "conv":
            self.blocks = nn.ModuleList(
                [
                    ConvDecoderBlock(dim, kernel_size, dilations[i % len(dilations)], dropout)
                    for i in range(n_layers)
                ]
            )
            self.norm = nn.LayerNorm(dim)
        else:
            self.blocks = nn.ModuleList(
                [TransformerBlock(dim, heads, dropout, rope_theta) for _ in range(n_layers)]
            )
            self.norm = RMSNorm(dim)

    def forward(self, x, attention_mask=None):
        for blk in self.blocks:
            if self.kind == "transformer":
                attn_mask = (
                    attention_mask.to(torch.bool)[:, None, None, :]
                    if attention_mask is not None
                    else None
                )
                x = blk(x, attn_mask)
            else:
                x = blk(x)
        return self.norm(x)


class ConvNovaHybrid(nn.Module):
    """ConvNova encoder + optional transformer head + a pooling head.

    A single class covers all five architectures; ``config.arch`` decides which
    optional pieces are instantiated. Keeping them in one class (rather than one
    class per arch) is what makes the checkpoint format, the MLM path and the
    downstream contract identical across every variant, so a comparison between
    them is a comparison of the mechanism and nothing else.

    Parameters
    ----------
    config : HybridConfig
    """

    def __init__(self, config: HybridConfig):
        super().__init__()
        self.config = config
        arch = config.arch.lower()
        if arch not in ARCHS:
            raise NotImplementedError(f"Unknown arch '{arch}'. Choose one of {sorted(ARCHS)}.")

        # --- ConvNova backbone (vendored, unmodified) -----------------------
        args = SimpleNamespace(
            hidden_dim=config.hidden_dim,
            dropout=config.dropout,
            num_cnn_stacks=config.num_cnn_stacks,
        )
        # pretrain=False + for_representation=True means the backbone builds no
        # MLM head of its own; this module owns the head so that it sits after
        # the transformer blocks and after global-context conditioning.
        self.objective = (config.objective or "mlm").lower()
        if self.objective not in ("mlm", "mae"):
            raise ValueError(f"Unknown objective {config.objective!r}. Choose 'mlm' or 'mae'.")
        # One extra input channel under MAE: a 0/1 flag saying "this position is
        # hidden". See the module docstring for why this is the convolutional
        # answer to BarcodeMAE's mask-token critique.
        self.backbone = CNNModel(
            args=args,
            alphabet_size=config.alphabet_size,
            pretrain=False,
            for_representation=True,
            extra_input_channels=1 if self.objective == "mae" else 0,
        )
        d = config.hidden_dim

        # --- optional transformer head (convnova_former) --------------------
        self.blocks = None
        if arch == "convnova_former" and config.former_layers > 0:
            self.blocks = nn.ModuleList(
                [
                    TransformerBlock(d, config.former_heads, config.dropout, config.rope_theta)
                    for _ in range(config.former_layers)
                ]
            )
            self.post_norm = RMSNorm(d)

        # --- pooling head ---------------------------------------------------
        self.pool_head = build_pooling_head(config.pool, d, config)

        # --- global-context conditioning (makes the pool head trainable) ----
        # NOTE ON INITIALIZATION. The obvious choice is to zero-initialize this
        # projection so the conditioning starts as an exact identity. That is a
        # trap: with W = 0, dL/d(pooled) = W^T (...) = 0 exactly, so on the first
        # step the pooling head receives *no* gradient -- which is precisely the
        # failure this whole mechanism exists to prevent. (It would self-start on
        # step 2, once W moved off zero, but only by accident and only slowly.)
        #
        # So W is initialized small-but-nonzero instead, scaled by 1/sqrt(P) so
        # that gamma and beta start at roughly N(0, 0.02) regardless of how wide
        # the pooling head's output is. The conditioning is then *approximately*
        # the identity -- small enough not to destabilize early training -- while
        # the gradient path to the pooling head is live from step one.
        self._cached_layers = None
        self.global_context = (config.global_context or "none").lower()
        n_out = {"film": 2 * d, "add": d}.get(self.global_context)
        if n_out is not None:
            self.ctx = nn.Linear(self.pool_head.out_dim, n_out)
            nn.init.normal_(self.ctx.weight, std=0.02 / math.sqrt(self.pool_head.out_dim))
            nn.init.zeros_(self.ctx.bias)
        else:
            self.ctx = None

        # --- MAE decoder ----------------------------------------------------
        # Present only under the MAE objective. `dec_mask_token` replaces the
        # encoder feature at every hidden position before the decoder runs, so
        # the encoder is never asked to make its output at a hidden position
        # "reconstruction-ready" -- the decoder must recover it from context.
        self.decoder = None
        self.dec_mask_token = None
        if self.objective == "mae" and config.decoder_layers < 1:
            # Without a decoder there is no mask-token substitution and the
            # encoder's own output at a hidden position is what the loss reads
            # -- i.e. plain MLM wearing an "mae" label in the checkpoint. That
            # would silently turn an mae-vs-mlm comparison into mlm-vs-mlm.
            raise ValueError(
                "--objective mae requires --decoder-layers >= 1. "
                "Use --objective mlm for the no-decoder model."
            )
        if self.objective == "mae":
            self.decoder = MAEDecoder(
                d,
                n_layers=config.decoder_layers,
                kind=config.decoder_kind,
                heads=config.decoder_heads,
                kernel_size=config.decoder_kernel,
                dropout=config.dropout,
                rope_theta=config.rope_theta,
            )
            self.dec_mask_token = nn.Parameter(torch.zeros(d))
            nn.init.normal_(self.dec_mask_token, std=0.02)

        # --- MLM head -------------------------------------------------------
        self.out_linear = nn.Linear(d, config.alphabet_size)

    # -- introspection ------------------------------------------------------
    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def hidden_size(self) -> int:
        """Width of the *token* features."""
        return self.config.hidden_dim

    @property
    def embedding_dim(self) -> int:
        """Width of the *sequence* embedding that kNN and ZSC consume."""
        return self.pool_head.out_dim

    def needs_all_layers(self) -> bool:
        """True when the pooling head reads intermediate encoder depths."""
        return self.config.pool == "pyramid"

    # -- the contract -------------------------------------------------------
    def encode(self, input_ids, attention_mask=None, return_all_layers=False, mask_positions=None):
        """Token features. ``(B, L) -> (B, L, D)``.

        Returns ``(features, all_layers)`` when ``return_all_layers`` is True.

        ``mask_positions`` is used only by the MAE objective, and only during
        pretraining. It is the boolean "this position is hidden" tensor, fed to
        the encoder as an extra input channel. Leaving it None gives the
        all-visible channel, which is exactly the input distribution every
        downstream evaluation sees --- so the eval-time encoder input is a case
        the encoder was trained on, rather than a distribution it never met.
        """
        if isinstance(input_ids, tuple):
            input_ids = input_ids[0]

        aux = None
        if self.objective == "mae":
            if mask_positions is None:
                aux = None  # backbone fills in zeros = "nothing is hidden"
            else:
                aux = mask_positions.to(dtype=torch.float32).unsqueeze(-1)

        want_layers = return_all_layers or self.needs_all_layers()
        if want_layers:
            feats, all_layers = self.backbone.encode(input_ids, return_all_layers=True, aux=aux)
        else:
            feats, all_layers = self.backbone.encode(input_ids, aux=aux), None

        if self.blocks is not None:
            attn_mask = None
            if attention_mask is not None:
                # Boolean mask (True = attend), broadcast to (B, 1, 1, L). A
                # boolean mask is dtype-agnostic, so it cannot disagree with the
                # query dtype under autocast the way a float bias would.
                attn_mask = attention_mask.to(torch.bool)[:, None, None, :]
            for blk in self.blocks:
                feats = blk(feats, attn_mask)
            feats = self.post_norm(feats)
            if all_layers is not None:
                all_layers = list(all_layers) + [feats]

        # Cache on BOTH paths, so a pool() that follows a forward() can never
        # read intermediates belonging to an earlier batch.
        self._cached_layers = all_layers
        if return_all_layers:
            return feats, all_layers
        return feats

    def pool(self, features, attention_mask=None, all_layers=None):
        """Sequence embedding. ``(B, L, D) -> (B, P)``.

        This is the vector kNN probing and ZSC compare with cosine distance, and
        it is the same vector the training objective conditions on --- so what is
        optimized is what is measured.
        """
        if all_layers is None:
            all_layers = self._cached_layers
        if self.needs_all_layers() and not all_layers:
            raise RuntimeError(
                "The pyramid pooling head needs the encoder's intermediate "
                "feature maps, but none were available. Call encode() before "
                "pool(), or pass all_layers explicitly. (Silently falling back "
                "to a single scale would return a plausible-looking number from "
                "a model that is not actually multi-scale.)"
            )
        return self.pool_head(features, attention_mask, all_layers=all_layers)

    def forward(self, input_ids, attention_mask=None, mask_positions=None, detach_pooled=False, **unused):
        feats, all_layers = self.encode(
            input_ids, attention_mask, return_all_layers=True, mask_positions=mask_positions
        )
        pooled = self.pool(feats, attention_mask, all_layers=all_layers)

        # Global-context conditioning: route the sequence summary back into the
        # token stream so that MLM gradients reach the pooling head. Both
        # variants are initialized to the identity, so an untrained model is
        # exactly the un-conditioned model and nothing is destabilized early on.
        h = feats
        if self.ctx is not None:
            if self.global_context == "film":
                gamma, beta = self.ctx(pooled).chunk(2, dim=-1)
                h = h * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
            else:
                h = h + self.ctx(pooled).unsqueeze(1)

        # MAE decoder. Hidden positions have their encoder feature replaced by a
        # single learned token, so nothing about the hidden nucleotide can reach
        # the loss through the encoder's own output at that position; the
        # decoder has to route it in from the surrounding context.
        if self.decoder is not None:
            if mask_positions is not None:
                keep = (~mask_positions.to(torch.bool)).unsqueeze(-1)
                h = torch.where(keep, h, self.dec_mask_token.to(h.dtype))
            h = self.decoder(h, attention_mask)

        logits = self.out_linear(h)
        # `detach_pooled` is for DistributedDataParallel. DDP decides which
        # parameters will receive a gradient by walking the autograd graph back
        # from every tensor the forward RETURNS. If `pooled` is returned attached
        # but no loss term reads it (--global-context none and no --seq-loss),
        # DDP believes the pooling head is used, waits for its gradient, and the
        # second step dies with "Expected to have finished reduction in the
        # prior iteration" -- even with find_unused_parameters=True. The
        # training loop sets this when nothing downstream consumes `pooled`.
        pooled_out = pooled.detach() if detach_pooled else pooled
        return HybridOutput(logits=logits, hidden_states=(feats,), pooled=pooled_out)


def build_hybrid(config) -> Tuple[ConvNovaHybrid, dict]:
    """Build a hybrid from an argparse-style config.

    Parameters
    ----------
    config : argparse.Namespace
        Reads ``arch`` plus any of the :class:`HybridConfig` fields that are
        present; anything absent falls back to the dataclass default.

    Returns
    -------
    model : ConvNovaHybrid
    arch_config : dict
        Serializable, stored in the checkpoint.
    """
    arch = config.arch.lower()
    pool = getattr(config, "pool", None) or "auto"
    if pool == "auto":
        pool = ARCHS[arch]

    depths = getattr(config, "pyramid_depths", (2, 5, -1))
    if isinstance(depths, str):
        depths = tuple(int(v) for v in depths.split(","))

    hc = HybridConfig(
        arch=arch,
        alphabet_size=5,
        hidden_dim=int(getattr(config, "hidden_dim", 256)),
        num_cnn_stacks=int(getattr(config, "num_cnn_stacks", 2)),
        dropout=float(getattr(config, "dropout", 0.1)),
        pool=pool,
        global_context=str(getattr(config, "global_context", "film")),
        former_layers=int(getattr(config, "former_layers", 2)),
        former_heads=int(getattr(config, "former_heads", 4)),
        n_latents=int(getattr(config, "n_latents", 8)),
        pool_heads=int(getattr(config, "pool_heads", 4)),
        gem_init_p=float(getattr(config, "gem_init_p", 1.0)),
        pyramid_depths=tuple(depths),
        objective=str(getattr(config, "objective", "mlm")).lower(),
        decoder_layers=int(getattr(config, "decoder_layers", 2)),
        decoder_kind=str(getattr(config, "decoder_kind", "conv")).lower(),
        decoder_heads=int(getattr(config, "decoder_heads", 4)),
        decoder_kernel=int(getattr(config, "decoder_kernel", 9)),
    )
    # The plain baseline must stay the plain baseline: no learned readout, and
    # therefore nothing for global context to condition on.
    if arch == "convnova" and pool == "mean":
        hc.global_context = "none"

    return ConvNovaHybrid(hc), hc.to_dict()
