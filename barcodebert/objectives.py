r"""
Sequence-level self-supervised objectives.

Motivation
----------
The two evaluation protocols this repository cares about most --- **kNN
probing** and **zero-shot clustering (ZSC)** --- never look at the MLM head.
Both of them read out a single vector per barcode::

    h = model.pool( model.encode(x), attention_mask )

and then compare those vectors with a **cosine** metric (kNN directly; ZSC via
UMAP with ``metric="cosine"`` followed by Ward agglomerative clustering).

Masked language modelling never optimizes that vector. It optimizes *per-token*
predictions, and a sequence-level summary of those token states is only
incidentally a good representation. In practice this shows up as two failure
modes that hurt kNN and ZSC simultaneously:

1. **Dimensional collapse.** Most of the variance of the mean-pooled vector
   concentrates in a few directions, so cosine distances are dominated by a
   handful of coordinates and fine-grained species structure is squashed.
2. **Offset sensitivity.** The same barcode read with a different random
   nucleotide offset, or with a different subset of k-mers visible, lands
   somewhere else in embedding space --- exactly the invariance kNN needs.

The objectives here fix both at once, without labels and without negatives:

* :func:`vicreg_loss` --- Variance-Invariance-Covariance
  regularization (Bardes et al., 2022). *Invariance* pulls two augmented views
  of the same barcode together (fixing 2). *Variance* forces every embedding
  dimension to keep a standard deviation of at least 1, which makes collapse
  impossible. *Covariance* decorrelates dimensions, spreading information
  across the whole vector (fixing 1). Decorrelated, unit-variance features are
  precisely the regime in which cosine distance and Ward linkage behave well.
* :func:`barlow_twins_loss` --- Barlow Twins (Zbontar et al., 2021). Same
  spirit, expressed as driving the cross-correlation matrix between the two
  views towards the identity.

Neither needs a large batch, a memory bank, a momentum encoder, or a queue,
which is what makes them practical on a single Colab GPU.

The two "views" are produced for free: the training loop already draws a random
mask for MLM, so we simply draw **two independent masks** of the same batch. The
MLM loss is computed on both views and averaged (so the token-level signal is
not weakened --- it is effectively doubled), and the sequence loss is computed
between the two pooled embeddings.

Crucially, the loss is applied to *exactly the same masked-mean-pooled vector
that the evaluation code reads out*, so pretraining optimizes the quantity that
is actually measured.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "masked_mean_pool",
    "Projector",
    "vicreg_loss",
    "barlow_twins_loss",
    "sequence_loss",
    "SEQUENCE_LOSSES",
]

SEQUENCE_LOSSES = ("none", "vicreg", "barlow")


# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #
def masked_mean_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Mean-pool token states, ignoring padding.

    This is a verbatim re-implementation of the pooling performed in
    ``baselines/datasets.py::representations_from_df``, kept in one place so
    that pretraining and evaluation cannot drift apart.

    Parameters
    ----------
    hidden_states : torch.Tensor
        Shape ``(B, L, D)``.
    attention_mask : torch.Tensor
        Shape ``(B, L)``, 1 for real tokens and 0 for padding.

    Returns
    -------
    torch.Tensor
        Shape ``(B, D)``.
    """
    mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
    summed = (hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1.0)
    return summed / counts


# --------------------------------------------------------------------------- #
# Expander / projector
# --------------------------------------------------------------------------- #
class Projector(nn.Module):
    """The expander MLP used by VICReg / Barlow Twins.

    Both methods apply their criterion in a **higher-dimensional** projected
    space, not on the backbone embedding itself. This is important: it lets the
    backbone embedding retain information that the criterion would otherwise
    destroy, and it is what keeps the method from over-regularizing.

    The projector is used **only during pretraining**. It is saved in the
    checkpoint for reproducibility but is never loaded at evaluation time, so
    kNN/ZSC still read the plain backbone embedding.

    Parameters
    ----------
    in_dim : int
        Backbone hidden size.
    hidden_dim : int
        Width of the projector's hidden layers.
    out_dim : int
        Width of the projected space the criterion acts on.
    n_layers : int, default=3
        Number of linear layers (>= 2).
    """

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 2048, n_layers: int = 3):
        super().__init__()
        if n_layers < 2:
            raise ValueError("Projector needs at least 2 layers.")
        layers = []
        d = in_dim
        for _ in range(n_layers - 1):
            layers += [nn.Linear(d, hidden_dim, bias=False), nn.BatchNorm1d(hidden_dim), nn.GELU()]
            d = hidden_dim
        layers += [nn.Linear(d, out_dim, bias=False)]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --------------------------------------------------------------------------- #
# Criteria
# --------------------------------------------------------------------------- #
def _off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """Return a flat view of the off-diagonal elements of a square matrix."""
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_loss(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    sim_coeff: float = 25.0,
    std_coeff: float = 25.0,
    cov_coeff: float = 1.0,
    eps: float = 1e-4,
):
    """VICReg loss between two projected views.

    Parameters
    ----------
    z_a, z_b : torch.Tensor
        Projected embeddings of the two views, shape ``(B, D)``.
    sim_coeff, std_coeff, cov_coeff : float
        Weights of the invariance, variance and covariance terms. The defaults
        are those of the original paper.
    eps : float
        Numerical floor inside the standard-deviation computation.

    Returns
    -------
    loss : torch.Tensor
        Scalar total loss.
    parts : dict
        The three unweighted components, for logging.
    """
    # Computed in fp32: the variance/covariance terms are numerically delicate
    # under fp16/bf16 autocast.
    z_a = z_a.float()
    z_b = z_b.float()
    n, d = z_a.shape

    # --- Invariance: the two views of one barcode must agree ----------------
    repr_loss = F.mse_loss(z_a, z_b)

    # --- Variance: every dimension keeps std >= 1 (collapse is impossible) --
    z_a_c = z_a - z_a.mean(dim=0)
    z_b_c = z_b - z_b.mean(dim=0)
    std_a = torch.sqrt(z_a_c.var(dim=0, unbiased=False) + eps)
    std_b = torch.sqrt(z_b_c.var(dim=0, unbiased=False) + eps)
    std_loss = 0.5 * (F.relu(1.0 - std_a).mean() + F.relu(1.0 - std_b).mean())

    # --- Covariance: decorrelate dimensions ---------------------------------
    if n > 1:
        cov_a = (z_a_c.T @ z_a_c) / (n - 1)
        cov_b = (z_b_c.T @ z_b_c) / (n - 1)
        cov_loss = _off_diagonal(cov_a).pow(2).sum() / d + _off_diagonal(cov_b).pow(2).sum() / d
    else:  # pragma: no cover - degenerate batch
        cov_loss = z_a.new_zeros(())

    loss = sim_coeff * repr_loss + std_coeff * std_loss + cov_coeff * cov_loss
    parts = {"inv": repr_loss.detach(), "var": std_loss.detach(), "cov": cov_loss.detach()}
    return loss, parts


def barlow_twins_loss(z_a: torch.Tensor, z_b: torch.Tensor, lambd: float = 5e-3, eps: float = 1e-5):
    """Barlow Twins loss between two projected views.

    Drives the cross-correlation matrix of the two (batch-normalized) views
    towards the identity: diagonal 1 gives invariance, zero off-diagonal gives
    redundancy reduction.

    Parameters
    ----------
    z_a, z_b : torch.Tensor
        Projected embeddings, shape ``(B, D)``.
    lambd : float
        Weight on the off-diagonal (redundancy) term.
    eps : float
        Floor on the per-dimension standard deviation.

    Returns
    -------
    loss : torch.Tensor
    parts : dict
    """
    z_a = z_a.float()
    z_b = z_b.float()
    n = z_a.shape[0]

    z_a = (z_a - z_a.mean(0)) / (z_a.std(0) + eps)
    z_b = (z_b - z_b.mean(0)) / (z_b.std(0) + eps)

    c = (z_a.T @ z_b) / n
    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
    off_diag = _off_diagonal(c).pow_(2).sum()
    loss = on_diag + lambd * off_diag
    return loss, {"on_diag": on_diag.detach(), "off_diag": off_diag.detach()}


def sequence_loss(name: str, z_a: torch.Tensor, z_b: torch.Tensor, config=None):
    """Dispatch to the configured sequence-level criterion.

    Parameters
    ----------
    name : {"none", "vicreg", "barlow"}
    z_a, z_b : torch.Tensor
        Projected embeddings of the two views.
    config : argparse.Namespace, optional
        Read for ``vicreg_sim``, ``vicreg_std``, ``vicreg_cov`` and
        ``barlow_lambda`` when present.
    """
    name = (name or "none").lower()
    if name == "none":
        zero = z_a.new_zeros(())
        return zero, {}
    # Leave autocast for the criterion itself. The `.float()` casts inside the
    # losses are not enough on their own: under an active fp16 autocast region
    # the `z.T @ z` covariance / cross-correlation matmuls are cast straight
    # back to fp16, where a 2048x2048 sum over a few hundred samples can exceed
    # 65504 -> inf -> NaN loss -> GradScaler skips every step. This bites on
    # T4 / P100 (no native bf16), not on A100 / L4.
    device_type = z_a.device.type if z_a.device.type in ("cuda", "cpu") else "cuda"
    with torch.autocast(device_type=device_type, enabled=False):
        return _sequence_loss_fp32(name, z_a.float(), z_b.float(), config)


def _sequence_loss_fp32(name, z_a, z_b, config=None):
    if name == "vicreg":
        return vicreg_loss(
            z_a,
            z_b,
            sim_coeff=getattr(config, "vicreg_sim", 25.0),
            std_coeff=getattr(config, "vicreg_std", 25.0),
            cov_coeff=getattr(config, "vicreg_cov", 1.0),
        )
    if name == "barlow":
        return barlow_twins_loss(z_a, z_b, lambd=getattr(config, "barlow_lambda", 5e-3))
    raise NotImplementedError(f"Unknown sequence loss '{name}'. Choose one of {SEQUENCE_LOSSES}.")
