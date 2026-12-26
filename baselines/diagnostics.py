"""
Embedding-space diagnostics.

kNN accuracy and ZSC AMI are both downstream of the *geometry* of the
mean-pooled embedding, but neither number tells you **why** a model scored what
it scored. These cheap, label-free statistics do, and they are the quantities
the VICReg / Barlow objectives in ``barcodebert/objectives.py`` directly
control --- so printing them next to the accuracy makes it visible whether a
change did what it was supposed to do.

Metrics
-------
effective_rank
    ``exp(H(p))`` where ``p`` are the singular values of the centred embedding
    matrix, normalized to sum to 1 (Roy & Vetterli, 2007). A value near ``D``
    means information is spread over all dimensions; a value near 1 means the
    embedding has collapsed onto a line. This is the single best early warning
    for dimensional collapse, and it moves before accuracy does.
explained_variance_ratio_top_k
    Fraction of variance in the leading ``k`` principal directions. High values
    mean cosine distance is dominated by a few coordinates.
uniformity
    ``log E[exp(-2 ||u - v||^2)]`` over L2-normalized embeddings (Wang & Isola,
    2020). *Lower is better* --- it measures how evenly the representations
    cover the hypersphere, which is what gives kNN room to separate species.
mean_cosine_similarity
    Average pairwise cosine similarity on a random subsample. A value close to
    1 means every barcode embeds to nearly the same direction.
intra_inter_ratio
    Mean within-class cosine distance divided by mean between-class cosine
    distance, computed against the true labels when they are available. Below 1
    is good; it is essentially "how easy is this space for a 1-NN classifier",
    and unlike accuracy it is continuous, so it shows partial progress.
"""

from __future__ import annotations

import numpy as np

__all__ = ["embedding_diagnostics", "print_embedding_diagnostics"]


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + eps)


def effective_rank(x: np.ndarray, eps: float = 1e-12) -> float:
    """Entropy-based effective rank of the centred embedding matrix."""
    xc = x - x.mean(axis=0, keepdims=True)
    # Economy SVD on a subsample is enough and keeps this O(seconds).
    s = np.linalg.svd(xc, compute_uv=False)
    p = s / (s.sum() + eps)
    p = p[p > eps]
    entropy = -(p * np.log(p)).sum()
    return float(np.exp(entropy))


def uniformity(x: np.ndarray, t: float = 2.0) -> float:
    """Wang & Isola uniformity on the unit hypersphere (lower is better)."""
    u = _l2_normalize(x)
    sq = np.maximum(2.0 - 2.0 * (u @ u.T), 0.0)
    iu = np.triu_indices(u.shape[0], k=1)
    return float(np.log(np.exp(-t * sq[iu]).mean() + 1e-12))


def embedding_diagnostics(X: np.ndarray, y: np.ndarray | None = None, max_points: int = 4000, seed: int = 0):
    """Compute label-free (and, if ``y`` is given, label-aware) geometry stats.

    Parameters
    ----------
    X : np.ndarray
        Embeddings, shape ``(N, D)``.
    y : np.ndarray, optional
        Labels, shape ``(N,)``. Enables the intra/inter class statistics.
    max_points : int
        Subsample size; the pairwise terms are O(n^2), so this caps the cost.
    seed : int
        Subsampling seed, so the numbers are comparable across runs.

    Returns
    -------
    dict
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X)
    n, d = X.shape
    idx = rng.choice(n, size=min(max_points, n), replace=False)
    # Subsample *before* promoting to float64. Promoting the full matrix first
    # would allocate a second copy of the whole reference set (~6 GB for
    # BIOSCAN-5M at 768 dims) and OOM Colab.
    Xs = np.asarray(X[idx], dtype=np.float64)

    er = effective_rank(Xs)
    stats = {
        "n_points": int(n),
        "dim": int(d),
        "effective_rank": er,
        "effective_rank_ratio": er / d,
        "mean_norm": float(np.linalg.norm(Xs, axis=1).mean()),
        "uniformity": uniformity(Xs),
    }

    # Variance concentration
    xc = Xs - Xs.mean(axis=0, keepdims=True)
    s = np.linalg.svd(xc, compute_uv=False)
    var = s**2
    var = var / (var.sum() + 1e-12)
    for k in (1, 10, 50):
        if k <= var.shape[0]:
            stats[f"var_top{k}"] = float(var[:k].sum())

    U = _l2_normalize(Xs)
    cos = U @ U.T
    iu = np.triu_indices(U.shape[0], k=1)
    stats["mean_cosine_similarity"] = float(cos[iu].mean())

    if y is not None:
        ys = np.asarray(y)[idx]
        same = ys[:, None] == ys[None, :]
        same_pairs = same[iu]
        dist = 1.0 - cos[iu]
        if same_pairs.any() and (~same_pairs).any():
            intra = float(dist[same_pairs].mean())
            inter = float(dist[~same_pairs].mean())
            stats["intra_class_cosine_distance"] = intra
            stats["inter_class_cosine_distance"] = inter
            stats["intra_inter_ratio"] = intra / (inter + 1e-12)
            stats["n_classes_in_sample"] = int(np.unique(ys).shape[0])
    return stats


def print_embedding_diagnostics(X, y=None, title="Embedding diagnostics", max_points=4000, seed=0):
    """Compute and pretty-print :func:`embedding_diagnostics`."""
    stats = embedding_diagnostics(X, y, max_points=max_points, seed=seed)
    print(f"\n{title}:")
    for k, v in stats.items():
        if isinstance(v, int):
            print(f"  {k + ' ':.<32s}{v:12d}")
        else:
            print(f"  {k + ' ':.<32s}{v:12.4f}")
    print(
        "  (higher effective_rank and lower uniformity / intra_inter_ratio\n"
        "   generally track better kNN accuracy and ZSC AMI)",
        flush=True,
    )
    return stats
