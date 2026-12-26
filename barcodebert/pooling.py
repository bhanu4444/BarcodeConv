"""
Sequence-pooling heads.

Why this module exists
----------------------
kNN probing and zero-shot clustering (ZSC) never look at the MLM head. Both
reduce a barcode to **one vector** and compare vectors with cosine distance::

    h = pool( encoder(x), attention_mask )

so the pooling operator is not a detail --- it is half the model, as far as
those two metrics are concerned.

The empirical observation that motivates everything here: **for ConvNova,
max-pooling beats mean-pooling** on kNN, while for BarcodeBERT (a transformer)
mean-pooling is the standard choice. That is not a quirk, it follows from what
the two encoders produce:

* A dilated-gated CNN's channels are **motif detectors**. Channel *c* fires
  strongly at the handful of positions where its motif occurs. For species
  identification the question is "does this diagnostic motif occur *anywhere* in
  the barcode", which is exactly ``max`` over positions.
* ``mean`` over 660 positions divides that spike by 660. A motif that occurs
  once contributes ~0.15% of the pooled value, and is swamped by the background
  activation of the other 659 positions. Mean-pooling measures *average motif
  density*; max-pooling measures *motif presence*. For a 658 bp COI barcode
  where species differ at a small number of diagnostic sites, presence is the
  right question.
* Mean is also the right answer for a transformer, whose token states are
  already contextualized summaries rather than local detector responses --- so
  the two findings are consistent, not contradictory.

But hard ``max`` has real costs:

* Only one position per channel receives gradient, so learning is sparse and
  noisy.
* It discards multiplicity: a motif occurring five times looks identical to a
  motif occurring once, even though repeat structure is informative.
* It is not robust: a single sequencing error or a mis-called base can set the
  maximum for a channel, and the embedding moves. For ZSC, where Ward linkage
  is sensitive to outliers, that is worse than for kNN --- which is consistent
  with max helping kNN more than ZSC.

So rather than pick one, the heads below **learn where to sit between them**,
and generalize the "select the informative position" idea in ways hard max
cannot.

The heads
---------
``mean`` / ``max``
    The two fixed baselines, for ablation. Both mask padding correctly.
``gem``
    **Generalized mean with a learnable per-channel exponent.** Implemented in
    log-sum-exp form,

    .. math:: \\mathrm{pool}_c(x) = \\frac{1}{p_c}\\log\\Big(\\frac{1}{N}\\sum_i e^{p_c x_{ic}}\\Big)

    which is the smooth maximum: :math:`p_c \\to 0` recovers the mean,
    large :math:`p_c` approaches the max, and intermediate values give a
    soft-max-like average over the top activations.

    Exactly, the large-:math:`p` limit is :math:`\\max_i x_i - \\log(N)/p`, i.e.
    the max minus a term that vanishes as :math:`p` grows. With the ``p <= 50``
    clamp and ``N = 660`` that residual is ``log(660)/50 = 0.13`` --- a *constant
    per channel*, so it shifts the embedding but does not reorder anything within
    a channel. The head can therefore get arbitrarily close to max-pooling but
    never expresses it exactly; raise the clamp if you need it tighter.

    Each channel gets its own :math:`p_c`, so a channel holding a sharply
    diagnostic motif can become max-like while a channel holding a diffuse
    compositional signal (GC content, codon bias) stays mean-like. Learned-exponent pooling (GeM) is the standard
    readout in image *retrieval*, which is the same problem shape as kNN probing.

    The log-sum-exp form is used rather than the classical power-mean
    :math:`(\\frac{1}{N}\\sum x^p)^{1/p}` because ConvNova features are
    post-LayerNorm and therefore **signed**; the power form needs
    ``clamp(min=eps)`` and throws the negative half of every channel away. The
    LSE form is defined for all reals, and is computed via ``logsumexp`` so it
    is numerically stable in fp16/bf16. The classical form is still available as
    ``gem_power`` for comparison with the retrieval literature.
``attn``
    Single learned query attending over positions --- one soft selection shared
    by all channels.
``meanmax``
    Concatenation of masked mean and masked max. The cheap, no-new-ideas way to
    keep both signals; a useful control for whether ``gem`` earns its parameters.
``perceiver``
    ``K`` learned latent queries cross-attend to the feature map, each returning
    its own weighted read-out, concatenated. This is the **differentiable
    generalization of max-pooling**: hard max is "for each channel, take the
    argmax position"; this is "for each of K latents, take a content-addressed
    soft selection over positions, with a learned notion of what to look for".
    Cost is O(L.K), not O(L^2).
``pyramid``
    A separate ``gem`` head at several encoder depths, concatenated. See
    :class:`PyramidPool`.

All heads take ``(features, attention_mask)`` with features ``(B, L, D)`` and
mask ``(B, L)``, and return ``(B, out_dim)``. Every one of them excludes padding
exactly --- a padded position must never be able to win a max or move a mean.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "POOLING_HEADS",
    "build_pooling_head",
    "masked_mean",
    "masked_max",
    "MeanPool",
    "MaxPool",
    "MeanMaxPool",
    "GeMPool",
    "AttentionPool",
    "PerceiverPool",
    "PyramidPool",
]

POOLING_HEADS = ("mean", "max", "meanmax", "gem", "gem_power", "attn", "perceiver", "pyramid")

_NEG_INF = -1e4  # fp16-safe stand-in for -inf


def _mask_to_float(features: torch.Tensor, attention_mask):
    """Return a ``(B, L, 1)`` float mask matching ``features``' dtype/device."""
    if attention_mask is None:
        return torch.ones(
            features.shape[0], features.shape[1], 1, dtype=features.dtype, device=features.device
        )
    return attention_mask.to(features.dtype).unsqueeze(-1)


def masked_mean(features: torch.Tensor, attention_mask=None) -> torch.Tensor:
    """Mean over non-padding positions. ``(B, L, D) -> (B, D)``."""
    m = _mask_to_float(features, attention_mask)
    return (features * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def masked_max(features: torch.Tensor, attention_mask=None) -> torch.Tensor:
    """Max over non-padding positions. ``(B, L, D) -> (B, D)``."""
    if attention_mask is None:
        return features.max(dim=1).values
    keep = attention_mask.to(torch.bool).unsqueeze(-1)
    # A large finite negative rather than -inf: -inf would produce NaNs under
    # fp16 autocast if a row were ever fully padded.
    return features.masked_fill(~keep, _NEG_INF).max(dim=1).values


class _PoolHead(nn.Module):
    """Base class: every head reports the width of the vector it produces."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.in_dim = in_dim

    @property
    def out_dim(self) -> int:  # pragma: no cover - overridden
        raise NotImplementedError

    def forward(self, features, attention_mask=None, all_layers=None):
        raise NotImplementedError


class MeanPool(_PoolHead):
    """Masked mean. Zero parameters; the original BarcodeBERT readout."""

    @property
    def out_dim(self):
        return self.in_dim

    def forward(self, features, attention_mask=None, all_layers=None):
        return masked_mean(features, attention_mask)


class MaxPool(_PoolHead):
    """Masked max. Zero parameters; the readout that worked better for ConvNova."""

    @property
    def out_dim(self):
        return self.in_dim

    def forward(self, features, attention_mask=None, all_layers=None):
        return masked_max(features, attention_mask)


class MeanMaxPool(_PoolHead):
    """``[mean ; max]``. Zero parameters, twice the width."""

    @property
    def out_dim(self):
        return 2 * self.in_dim

    def forward(self, features, attention_mask=None, all_layers=None):
        return torch.cat(
            [masked_mean(features, attention_mask), masked_max(features, attention_mask)], dim=-1
        )


class GeMPool(_PoolHead):
    """Generalized-mean pooling with a learnable per-channel exponent.

    Parameters
    ----------
    in_dim : int
        Feature width.
    mode : {"lse", "power"}
        ``"lse"``: :math:`\\frac{1}{p}\\log \\mathrm{mean}_i e^{p x_i}`, defined
        for signed features (the default, and the right choice for ConvNova's
        post-LayerNorm activations).
        ``"power"``: the classical :math:`(\\mathrm{mean}_i x_i^p)^{1/p}`, which
        requires clamping the features to be positive.
    init_p : float
        Initial exponent, shared by all channels. ``1.0`` starts the head
        between mean and max and lets training move each channel from there.
    per_channel : bool
        One exponent per channel (default) or a single scalar.
    learnable : bool
        If False the exponent is a fixed buffer --- useful for reproducing a
        plain smooth-max readout without adding parameters.

    Notes
    -----
    The exponent is stored as ``rho`` and read as ``p = softplus(rho)``, which
    keeps it strictly positive without a constraint or a clamp in the optimizer.
    """

    def __init__(self, in_dim, mode="lse", init_p=1.0, per_channel=True, learnable=True, eps=1e-6):
        super().__init__(in_dim)
        if mode not in ("lse", "power"):
            raise ValueError(f"GeM mode must be 'lse' or 'power', got {mode!r}")
        self.mode = mode
        self.eps = eps
        shape = (in_dim,) if per_channel else (1,)
        # softplus(rho) = init_p  =>  rho = log(exp(init_p) - 1)
        rho0 = math.log(math.expm1(max(init_p, 1e-4)))
        rho = torch.full(shape, rho0)
        if learnable:
            self.rho = nn.Parameter(rho)
        else:
            self.register_buffer("rho", rho)

    @property
    def out_dim(self):
        return self.in_dim

    def current_p(self) -> torch.Tensor:
        """The exponents actually in use. Handy for logging what was learned."""
        return F.softplus(self.rho)

    def forward(self, features, attention_mask=None, all_layers=None):
        # fp32 throughout: exp() of a bf16 activation loses far too much
        # precision, and this is a negligible part of the runtime.
        x = features.float()
        p = F.softplus(self.rho.float()).clamp(min=1e-3, max=50.0)

        if attention_mask is None:
            keep = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        else:
            keep = attention_mask.to(torch.bool)
        n = keep.sum(dim=1).clamp(min=1).to(x.dtype)  # (B,)

        if self.mode == "power":
            x = x.clamp(min=self.eps)
            xp = x.pow(p)
            xp = xp * keep.unsqueeze(-1).to(xp.dtype)
            out = (xp.sum(dim=1) / n.unsqueeze(-1)).pow(1.0 / p)
            return out.to(features.dtype)

        # Log-sum-exp form, stabilized by subtracting the per-channel masked max.
        z = x * p  # (B, L, D)
        z = z.masked_fill(~keep.unsqueeze(-1), _NEG_INF)
        z_max = z.max(dim=1, keepdim=True).values  # (B, 1, D)
        z_max = z_max.detach()
        e = torch.exp(z - z_max)
        e = e * keep.unsqueeze(-1).to(e.dtype)
        s = e.sum(dim=1)  # (B, D)
        out = (z_max.squeeze(1) + torch.log(s / n.unsqueeze(-1) + 1e-12)) / p
        return out.to(features.dtype)


class AttentionPool(_PoolHead):
    """Single learned query attending over positions.

    One shared soft selection: every channel is read out at the same set of
    weights. Cheaper and lower-variance than :class:`PerceiverPool`, but it can
    only attend to one thing at a time, which is the reason the Perceiver head
    exists.
    """

    def __init__(self, in_dim, hidden=None, dropout=0.0):
        super().__init__(in_dim)
        hidden = hidden or in_dim
        self.score = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 1)
        )

    @property
    def out_dim(self):
        return self.in_dim

    def forward(self, features, attention_mask=None, all_layers=None):
        scores = self.score(features).squeeze(-1)  # (B, L)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.to(torch.bool), _NEG_INF)
        w = torch.softmax(scores.float(), dim=1).to(features.dtype)
        return torch.einsum("bl,bld->bd", w, features)


class PerceiverPool(_PoolHead):
    """``K`` learned latent queries cross-attending to the feature map.

    Each latent is a learned "what should I look for" vector; cross-attention
    finds where in the barcode that thing is and reads it out. The ``K`` reads
    are concatenated, so the sequence embedding is ``K * head_dim`` wide.

    Read this as a **soft, learned, multi-slot max-pool**: hard max asks "for
    each channel, which single position is largest"; this asks "for each of K
    learned motif queries, what is the content-weighted average of the positions
    that match it". It keeps max-pooling's selectivity while restoring dense
    gradients and the ability to aggregate several occurrences of a motif.

    Parameters
    ----------
    in_dim : int
        Feature width.
    n_latents : int
        Number of slots ``K``.
    n_heads : int
        Attention heads per cross-attention.
    latent_dim : int, optional
        Width of each slot. Defaults to ``in_dim // 4`` so that the concatenated
        output stays a sane size.
    """

    def __init__(self, in_dim, n_latents=8, n_heads=4, latent_dim=None, dropout=0.0):
        super().__init__(in_dim)
        latent_dim = latent_dim or max(32, in_dim // 4)
        if latent_dim % n_heads != 0:
            latent_dim = n_heads * max(1, latent_dim // n_heads)
        self.n_latents = n_latents
        self.latent_dim = latent_dim
        self.n_heads = n_heads
        self.head_dim = latent_dim // n_heads

        self.latents = nn.Parameter(torch.randn(n_latents, latent_dim) * 0.02)
        self.norm_kv = nn.LayerNorm(in_dim)
        self.norm_q = nn.LayerNorm(latent_dim)
        self.to_q = nn.Linear(latent_dim, latent_dim, bias=False)
        self.to_k = nn.Linear(in_dim, latent_dim, bias=False)
        self.to_v = nn.Linear(in_dim, latent_dim, bias=False)
        self.proj = nn.Linear(latent_dim, latent_dim, bias=False)
        self.ffn = nn.Sequential(
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, 2 * latent_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * latent_dim, latent_dim),
        )
        self.out_norm = nn.LayerNorm(latent_dim)

    @property
    def out_dim(self):
        return self.n_latents * self.latent_dim

    def forward(self, features, attention_mask=None, all_layers=None):
        B, L, _ = features.shape
        kv = self.norm_kv(features)
        q = self.to_q(self.norm_q(self.latents)).unsqueeze(0).expand(B, -1, -1)  # (B, K, Dl)
        k = self.to_k(kv)
        v = self.to_v(kv)

        def split(t, n):
            return t.view(B, n, self.n_heads, self.head_dim).transpose(1, 2)

        q = split(q, self.n_latents)
        k = split(k, L)
        v = split(v, L)

        attn_mask = None
        if attention_mask is not None:
            # (B, 1, 1, L) boolean, True = attend. Boolean rather than an
            # additive float bias so the mask dtype can never disagree with the
            # query dtype under autocast.
            attn_mask = attention_mask.to(torch.bool)[:, None, None, :]

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(B, self.n_latents, self.latent_dim)
        out = self.proj(out)
        out = out + self.ffn(out)
        out = self.out_norm(out)
        return out.reshape(B, self.out_dim)


class PyramidPool(_PoolHead):
    """Multi-scale readout: a GeM head at several encoder depths, concatenated.

    ConvNova's dilation schedule is ``[1, 1, 2, 4, 8, ...]``, so successive
    blocks see exponentially wider windows. A readout taken only from the final
    block therefore has exactly **one** receptive field, and every downstream
    metric has to live with whatever scale that happens to be.

    That is a poor fit for the evaluation protocol, which asks two questions at
    two different scales:

    * **kNN at genus level** and **species discrimination** turn on a small
      number of diagnostic sites --- a *narrow* receptive field, where a
      single substitution is still visible and has not been averaged into its
      neighbourhood.
    * **ZSC / BIN clustering** turns on the overall composition and arrangement
      of motifs across the whole barcode --- a *wide* receptive field.

    Taking a pooled vector from an early, a middle and a late block and
    concatenating them lets the metric see both, in the spirit of feature
    pyramids in vision. Each scale gets its own learnable exponent, so an early
    block can be max-like (is this exact site present?) while a late block is
    mean-like (what is the overall composition?) --- which is precisely the
    mean-versus-max tension that motivated this module, resolved per scale
    instead of globally.

    Parameters
    ----------
    in_dim : int
        Feature width (identical at every ConvNova block).
    depths : sequence of int
        Indices into the ``all_layers`` list supplied by the encoder. Negative
        indices count from the end. ``-1`` is the final feature map.
    gem_mode, init_p :
        Passed through to each scale's :class:`GeMPool`.
    project_dim : int, optional
        If given, the concatenation is linearly projected to this width.
    """

    def __init__(self, in_dim, depths=(2, 5, -1), gem_mode="lse", init_p=1.0, project_dim=None):
        super().__init__(in_dim)
        self.depths = tuple(depths)
        self.heads = nn.ModuleList(
            [GeMPool(in_dim, mode=gem_mode, init_p=init_p) for _ in self.depths]
        )
        self.norm = nn.LayerNorm(in_dim * len(self.depths))
        self.project = (
            nn.Linear(in_dim * len(self.depths), project_dim, bias=False) if project_dim else None
        )
        self._out_dim = project_dim or in_dim * len(self.depths)

    @property
    def out_dim(self):
        return self._out_dim

    def forward(self, features, attention_mask=None, all_layers=None):
        if not all_layers:
            # The encoder did not hand us intermediates (this happens if a
            # pyramid head is attached to an encoder that cannot produce them).
            # Fall back to using the final feature map at every scale rather
            # than failing: the heads still differ by their learned exponents.
            all_layers = [features] * len(self.depths)
        picks = []
        n = len(all_layers)
        for head, d in zip(self.heads, self.depths):
            idx = d if d >= 0 else n + d
            idx = max(0, min(n - 1, idx))
            picks.append(head(all_layers[idx], attention_mask))
        out = self.norm(torch.cat(picks, dim=-1))
        if self.project is not None:
            out = self.project(out)
        return out


def build_pooling_head(name, in_dim, config=None):
    """Construct a pooling head by name.

    Parameters
    ----------
    name : str
        One of :data:`POOLING_HEADS`.
    in_dim : int
        Encoder feature width.
    config : argparse.Namespace, optional
        Read for ``n_latents``, ``pool_heads``, ``gem_init_p``, ``pyramid_depths``
        and ``dropout`` when present.

    Returns
    -------
    torch.nn.Module
        A head exposing ``.out_dim`` and
        ``forward(features, attention_mask=None, all_layers=None)``.
    """
    name = (name or "mean").lower()
    g = lambda k, d: getattr(config, k, d) if config is not None else d  # noqa: E731
    dropout = float(g("dropout", 0.1))

    if name == "mean":
        return MeanPool(in_dim)
    if name == "max":
        return MaxPool(in_dim)
    if name == "meanmax":
        return MeanMaxPool(in_dim)
    if name in ("gem", "gem_power"):
        return GeMPool(
            in_dim,
            mode="power" if name == "gem_power" else "lse",
            init_p=float(g("gem_init_p", 1.0)),
        )
    if name == "attn":
        return AttentionPool(in_dim, dropout=dropout)
    if name == "perceiver":
        return PerceiverPool(
            in_dim,
            n_latents=int(g("n_latents", 8)),
            n_heads=int(g("pool_heads", 4)),
            dropout=dropout,
        )
    if name == "pyramid":
        depths = g("pyramid_depths", (2, 5, -1))
        if isinstance(depths, str):
            depths = tuple(int(v) for v in depths.split(","))
        return PyramidPool(in_dim, depths=tuple(depths), init_p=float(g("gem_init_p", 1.0)))
    raise NotImplementedError(f"Unknown pooling head '{name}'. Choose one of {POOLING_HEADS}.")
