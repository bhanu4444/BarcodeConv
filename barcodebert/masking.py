"""
Masking strategies for DNA barcode pretraining.

Why this module exists
----------------------
The original loop masks nucleotides i.i.d. with probability ``p``. For a
*transformer* that is a reasonable task: predicting position ``i`` requires
attending somewhere, and with k-mer tokens each masked token hides ``k``
nucleotides at once.

For a *convolutional* encoder it is much weaker than it looks. ConvNova's first
gated block already has a receptive field of 9 nucleotides, so under i.i.d.
masking at p = 0.3 a masked position has, in expectation, 5.6 unmasked
neighbours inside a single kernel. COI barcodes are protein-coding and highly
conserved, so local interpolation from those neighbours solves most of the task.
The gradient signal that remains is dominated by short-range smoothing, and the
representation the model is pushed towards is a local one --- which is exactly
the wrong inductive pressure for a readout that has to separate congeneric
species by a handful of diagnostic sites hundreds of bases apart.

``span`` masking removes the local shortcut: contiguous runs of ``mean_span``
nucleotides are hidden together, so filling one in requires information from
outside the run. This is the SpanBERT / wav2vec 2.0 argument, and it matters
more here than it does for text because the encoder is local by construction.

Both strategies return a boolean tensor with the same semantics as before
(``True`` = this position is hidden and contributes to the loss), so nothing
downstream changes.
"""

import torch
import torch.nn.functional as F

__all__ = ["MASK_MODES", "draw_mask"]

MASK_MODES = ("iid", "span")


def draw_mask(shape, ratio, eligible=None, mode="iid", mean_span=8, device=None, generator=None):
    """Draw one boolean mask.

    Parameters
    ----------
    shape : tuple of int
        ``(batch, length)``.
    ratio : float
        Target fraction of *eligible* positions to hide. For ``mode="span"``
        this is the target in expectation, before intersecting with
        ``eligible``; the realized ratio is reported by the training loop.
    eligible : torch.Tensor, optional
        Boolean ``(batch, length)``. Positions that are allowed to be hidden
        (i.e. not padding, not special tokens). The returned mask is
        intersected with it, exactly as the original loop did.
    mode : {"iid", "span"}
        ``iid`` reproduces the original behaviour bit-for-bit given the same
        RNG state. ``span`` hides contiguous runs.
    mean_span : int
        Run length for ``mode="span"``. Ignored otherwise.
    device : torch.device, optional

    Returns
    -------
    torch.Tensor
        Boolean ``(batch, length)``, ``True`` where the position is hidden.
    """
    if mode not in MASK_MODES:
        raise ValueError(f"Unknown mask mode {mode!r}. Choose one of {MASK_MODES}.")

    def _rand():
        return torch.rand(shape, device=device, generator=generator)

    if mode == "iid":
        mask = _rand() < ratio
    else:
        span = max(1, int(mean_span))
        if span == 1:
            mask = _rand() < ratio
        else:
            # Choose the per-position span-start probability so that the
            # expected coverage of the union of spans is exactly `ratio`:
            # a position is left visible only if none of the `span` spans that
            # could cover it was started, i.e. (1 - p)**span = 1 - ratio.
            ratio = float(min(max(ratio, 0.0), 1.0 - 1e-6))
            p = 1.0 - (1.0 - ratio) ** (1.0 / span)
            # Draw starts over a padded window and crop, so that positions near
            # the two ends have the same number of candidate spans covering them
            # as positions in the middle. Without this the first and last
            # ~span/2 columns are systematically under-masked (at span=8,
            # ratio=0.5, position 0 would be hidden with p ~ 0.29, not 0.50).
            B, L = shape
            pad = span - 1
            starts = (
                torch.rand((B, L + 2 * pad), device=device, generator=generator) < p
            ).float()
            # Dilate each start into a run of `span` positions. max_pool1d with
            # stride 1 is a morphological dilation and is fully vectorized, so
            # this costs one kernel launch rather than a Python loop over spans.
            dilated = F.max_pool1d(
                starts.unsqueeze(1), kernel_size=span, stride=1, padding=0
            ).squeeze(1)
            # dilated has length (L + 2*pad) - span + 1 = L + span - 1; take the
            # centred L-column window.
            off = (dilated.shape[1] - L) // 2
            mask = dilated[:, off : off + L] > 0

    if eligible is not None:
        mask = mask & eligible
    return mask
