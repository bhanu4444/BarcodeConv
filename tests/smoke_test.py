#!/usr/bin/env python
"""
Fast self-test for the ConvNova hybrids.

Run this before spending GPU time. It takes about a minute and catches the
failure modes that otherwise only surface after an hour of pretraining:

* an architecture that does not honour the downstream contract,
* a pooling head that silently receives no gradient (the trap that would make
  every "learned" readout a fixed random function -- see hybrids.py),
* padding leaking into a pooled embedding,
* a checkpoint that cannot be reloaded into the right architecture,
* NaN/inf from GeM's exponentials or the VICReg terms under mixed precision.

Usage
-----
    python tests/smoke_test.py           # checks only, ~1 min on CPU
    python tests/smoke_test.py --e2e     # plus a real CLI pretrain + kNN run
    python tests/smoke_test.py --e2e-ddp # plus 2-process DDP pretraining (torchrun, CPU)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from barcodebert.hybrids import ARCHS, ConvNovaHybrid, HybridConfig, build_hybrid  # noqa: E402
from barcodebert.objectives import Projector, vicreg_loss  # noqa: E402
from barcodebert.pooling import POOLING_HEADS, build_pooling_head, masked_max, masked_mean  # noqa: E402

PASS, FAIL = "  [ok]  ", "  [FAIL]"
_failures = []


def check(name, fn):
    try:
        detail = fn()
        print(f"{PASS} {name}" + (f" -- {detail}" if detail else ""), flush=True)
    except Exception as exc:  # noqa: BLE001
        _failures.append((name, exc))
        print(f"{FAIL} {name} -- {type(exc).__name__}: {exc}", flush=True)


class _Cfg:
    """Small stand-in for the argparse namespace."""

    arch = "convnova"
    hidden_dim = 32
    num_cnn_stacks = 1
    dropout = 0.0
    pool = "auto"
    global_context = "film"
    former_layers = 1
    former_heads = 4
    n_latents = 4
    pool_heads = 2
    gem_init_p = 1.0
    pyramid_depths = (1, 3, -1)
    objective = "mlm"
    decoder_layers = 2
    decoder_kind = "conv"
    decoder_heads = 2
    decoder_kernel = 5
    seq_loss = "vicreg"
    vicreg_sim = 25.0
    vicreg_std = 25.0
    vicreg_cov = 1.0
    barlow_lambda = 5e-3


def _cfg(**kw):
    c = _Cfg()
    for k, v in kw.items():
        setattr(c, k, v)
    return c


def _batch(B=4, L=48, device="cpu"):
    x = torch.randint(0, 5, (B, L), device=device)
    m = torch.ones(B, L, dtype=torch.long, device=device)
    m[-1, L // 2 :] = 0  # one padded row, so masking is actually exercised
    return x, m


# --------------------------------------------------------------------------- #
# Pooling heads
# --------------------------------------------------------------------------- #
def t_pool_shapes():
    feats = torch.randn(4, 20, 32)
    mask = torch.ones(4, 20, dtype=torch.long)
    mask[0, 10:] = 0
    dims = {}
    for name in POOLING_HEADS:
        head = build_pooling_head(name, 32, _Cfg())
        layers = [feats] * 5
        out = head(feats, mask, all_layers=layers)
        assert out.shape == (4, head.out_dim), f"{name}: {out.shape} vs {head.out_dim}"
        assert torch.isfinite(out).all(), f"{name} produced non-finite values"
        dims[name] = head.out_dim
    return ", ".join(f"{k}:{v}" for k, v in dims.items())


def t_pool_ignores_padding():
    """A padded position must not be able to move a mean or win a max."""
    torch.manual_seed(0)
    feats = torch.randn(2, 12, 16)
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[:, 8:] = 0
    poisoned = feats.clone()
    poisoned[:, 8:] = 1e3  # would dominate every head if padding leaked
    worst = {}
    for name in ("mean", "max", "meanmax", "gem", "attn", "perceiver"):
        head = build_pooling_head(name, 16, _Cfg()).eval()
        with torch.no_grad():
            a = head(feats, mask)
            b = head(poisoned, mask)
        d = (a - b).abs().max().item()
        worst[name] = d
        assert d < 1e-3, f"{name}: padding leaked, max|delta| = {d:.3e}"
    return "max leak " + ", ".join(f"{k}={v:.1e}" for k, v in worst.items())


def t_gem_interpolates_mean_and_max():
    """GeM must reduce to the mean at small p and to the max at large p.

    This is the property the whole design rests on: the finding that max beats
    mean for ConvNova only becomes learnable if the head can actually reach both.
    """
    torch.manual_seed(0)
    feats = torch.randn(3, 40, 8)
    mask = torch.ones(3, 40, dtype=torch.long)

    import math

    p_hi = 40.0
    lo = build_pooling_head("gem", 8, _cfg(gem_init_p=0.001)).eval()
    hi = build_pooling_head("gem", 8, _cfg(gem_init_p=p_hi)).eval()
    with torch.no_grad():
        d_mean = (lo(feats, mask) - masked_mean(feats, mask)).abs().max().item()
        # The large-p limit of log-mean-exp is max - log(N)/p, not max. Compare
        # against that, otherwise the test can never pass at any finite p.
        offset = math.log(feats.shape[1]) / p_hi
        d_max = (hi(feats, mask) - (masked_max(feats, mask) - offset)).abs().max().item()
    assert d_mean < 1e-2, f"p->0 did not recover the mean (delta {d_mean:.3e})"
    assert d_max < 1e-2, f"large p did not approach the max (delta {d_max:.3e})"
    return f"|gem(p~0)-mean| = {d_mean:.1e}, |gem(p=40)-(max-log(N)/p)| = {d_max:.1e}"


def t_gem_is_learnable():
    """The exponent must actually receive gradient."""
    head = build_pooling_head("gem", 8, _Cfg())
    feats = torch.randn(4, 16, 8)
    mask = torch.ones(4, 16, dtype=torch.long)
    head(feats, mask).pow(2).sum().backward()
    g = head.rho.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    return f"|d loss / d rho| = {g.abs().sum().item():.3e}"


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
def t_all_archs_build_and_forward():
    x, m = _batch()
    rows = []
    for arch in sorted(ARCHS):
        model, arch_cfg = build_hybrid(_cfg(arch=arch))
        model.eval()
        with torch.no_grad():
            out = model(x, m)
        B, L = x.shape
        assert out.logits.shape == (B, L, 5), f"{arch}: logits {out.logits.shape}"
        assert out.hidden_states[-1].shape == (B, L, model.hidden_size)
        assert out.pooled.shape == (B, model.embedding_dim)
        assert torch.isfinite(out.logits).all(), f"{arch}: non-finite logits"
        assert isinstance(arch_cfg, dict) and arch_cfg["arch"] == arch
        rows.append(f"{arch}:{model.embedding_dim}")
    return "embed dims " + ", ".join(rows)


def t_encode_pool_contract():
    """The two calls the evaluation code makes must work for every arch."""
    x, m = _batch()
    for arch in sorted(ARCHS):
        model, _ = build_hybrid(_cfg(arch=arch))
        model.eval()
        with torch.no_grad():
            feats = model.encode(x, m)  # baselines/datasets.py calls this
            z = model.pool(feats, m)  # ... then this, via --pooling auto
        assert feats.shape == (x.shape[0], x.shape[1], model.hidden_size)
        assert z.shape == (x.shape[0], model.embedding_dim)
        assert torch.isfinite(z).all()
    return "encode() + pool() fine for all 5 architectures"


def t_baseline_is_untouched():
    """--arch convnova must remain the plain ConvNova baseline."""
    model, cfg = build_hybrid(_cfg(arch="convnova"))
    assert cfg["pool"] == "mean", cfg["pool"]
    assert cfg["global_context"] == "none", cfg["global_context"]
    assert model.blocks is None
    n_pool_params = sum(p.numel() for p in model.pool_head.parameters())
    assert n_pool_params == 0, f"baseline readout gained {n_pool_params} parameters"
    x, m = _batch()
    model.eval()
    with torch.no_grad():
        z = model.pool(model.encode(x, m), m)
        ref = masked_mean(model.encode(x, m), m)
    assert torch.allclose(z, ref, atol=1e-6)
    return "no learned readout, no context path, pooling == masked mean"


def t_mlm_trains_the_pooling_head():
    """THE critical test.

    MLM alone never touches the pooled vector, so without the global-context
    path a learned pooling head would sit at its initialization forever and the
    "learned" readout would be a fixed random function. Verify that the MLM loss
    alone produces gradient in the pooling head, and that it does not when the
    context path is switched off.
    """
    x, m = _batch()
    targets = x.clone()

    def pool_grad(global_context):
        torch.manual_seed(0)
        model, _ = build_hybrid(_cfg(arch="convnova_perceiver", global_context=global_context))
        out = model(x, m)
        loss = torch.nn.functional.cross_entropy(out.logits.reshape(-1, 5), targets.reshape(-1))
        loss.backward()
        g = model.pool_head.latents.grad
        return 0.0 if g is None else g.abs().sum().item()

    with_ctx = pool_grad("film")
    without_ctx = pool_grad("none")
    assert with_ctx > 0, "global context is on but the pooling head still gets no MLM gradient"
    assert without_ctx == 0, "expected no gradient without the context path"
    return f"|grad| with context = {with_ctx:.3e}, without = {without_ctx:.1f} (as designed)"


def t_context_starts_near_identity():
    """FiLM conditioning must start small -- but NOT exactly zero.

    An exactly-zero W would make dL/d(pooled) identically zero, which is the very
    failure the mechanism exists to prevent (see t_mlm_trains_the_pooling_head).
    So W is initialized small-but-nonzero: the conditioning is nearly inert at
    step 0, and the gradient path is live. This asserts "nearly", and the
    gradient test asserts "live" -- together they pin the intended behaviour.
    """
    torch.manual_seed(0)
    model, _ = build_hybrid(_cfg(arch="convnova_gem", global_context="film"))
    model.eval()
    x, m = _batch()
    with torch.no_grad():
        feats = model.encode(x, m)
        conditioned = model(x, m).logits
        plain = model.out_linear(feats)
    rel = ((conditioned - plain).abs().max() / plain.abs().max().clamp(min=1e-6)).item()
    assert 0.0 < rel < 0.25, f"conditioning at init is {rel:.3f} of the signal"
    return f"relative effect at init = {rel:.3f} (small, and non-zero by design)"


def t_former_uses_attention_mask():
    """Attention must not read padded positions.

    Tested on the block directly rather than end-to-end: ConvNova's receptive
    field (kernel 9, dilations up to 8) legitimately mixes padded positions into
    the last real ones, so an end-to-end delta is never zero and any threshold on
    it is arbitrary. Perturbing only the padded rows of the block's *input*
    isolates attention, where the correct answer is exactly zero.
    """
    from barcodebert.hybrids import TransformerBlock

    torch.manual_seed(0)
    blk = TransformerBlock(32, n_heads=4, dropout=0.0).eval()
    B, L, K = 2, 24, 16
    feats = torch.randn(B, L, 32)
    m = torch.ones(B, L, dtype=torch.long)
    m[:, K:] = 0
    attn_mask = m.to(torch.bool)[:, None, None, :]

    poisoned = feats.clone()
    poisoned[:, K:] = 1e3  # would dominate every attention row if the mask leaked

    with torch.no_grad():
        a = blk(feats, attn_mask)[:, :K]
        b = blk(poisoned, attn_mask)[:, :K]
    d = (a - b).abs().max().item()
    assert d < 1e-4, f"padded positions reached the real ones (delta {d:.3e})"
    return f"max|delta| at real positions = {d:.1e}"


def t_pyramid_reads_multiple_depths():
    model, _ = build_hybrid(_cfg(arch="convnova_pyramid"))
    assert model.needs_all_layers()
    x, m = _batch()
    feats, layers = model.encode(x, m, return_all_layers=True)
    assert layers is not None and len(layers) >= 3, f"got {0 if layers is None else len(layers)}"
    heads = model.pool_head.heads
    assert len(heads) == len(model.config.pyramid_depths)
    # Each scale must have its own exponent, otherwise it is not multi-scale.
    assert heads[0].rho is not heads[1].rho
    return f"{len(layers)} encoder depths available, {len(heads)} scales read"


# --------------------------------------------------------------------------- #
# Objective, precision, checkpoints
# --------------------------------------------------------------------------- #
def t_seq_loss_reaches_encoder():
    torch.manual_seed(0)
    model, _ = build_hybrid(_cfg(arch="convnova_gem"))
    proj = Projector(model.embedding_dim, 32, 32, n_layers=2)
    x, m = _batch(B=8)
    z_a = proj(model.pool(model.encode(x, m), m))
    z_b = proj(model.pool(model.encode(x, m), m))
    loss, _ = vicreg_loss(z_a, z_b)
    loss.backward()
    g = model.backbone.linear.weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
    return f"|grad into conv stem| = {g.abs().sum().item():.3e}"


def t_amp_numerics():
    """GeM exponentiates; make sure that survives fp16/bf16."""
    if not torch.cuda.is_available():
        return "skipped (no GPU)"
    dtypes = [torch.float16] + ([torch.bfloat16] if torch.cuda.is_bf16_supported() else [])
    x, m = _batch(device="cuda")
    for arch in sorted(ARCHS):
        model, _ = build_hybrid(_cfg(arch=arch))
        model = model.cuda().eval()
        for dt in dtypes:
            with torch.autocast("cuda", dtype=dt), torch.no_grad():
                out = model(x, m)
            assert torch.isfinite(out.logits).all(), f"{arch}/{dt}: non-finite logits"
            assert torch.isfinite(out.pooled).all(), f"{arch}/{dt}: non-finite pooled"
    return ", ".join(str(d).split(".")[-1] for d in dtypes)


def t_checkpoint_roundtrip():
    """Every architecture must reload bit-exactly from its own checkpoint."""
    from barcodebert.io import safe_save_model

    x, m = _batch()
    for arch in sorted(ARCHS):
        model, arch_cfg = build_hybrid(_cfg(arch=arch))
        model.eval()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "ckpt.pt")
            safe_save_model(
                {"model": model},
                path,
                config=argparse.Namespace(arch=arch, max_len=660, hidden_dim=_Cfg.hidden_dim),
                arch=arch,
                arch_config=arch_cfg,
                epoch=1,
            )
            ck = torch.load(path, map_location="cpu", weights_only=False)
            rebuilt = ConvNovaHybrid(HybridConfig.from_dict(ck["arch_config"]))
            rebuilt.load_state_dict(ck["model"])
            rebuilt.eval()
        with torch.no_grad():
            a = model.pool(model.encode(x, m), m)
            b = rebuilt.pool(rebuilt.encode(x, m), m)
        assert torch.allclose(a, b, atol=1e-6), f"{arch}: reloaded embedding differs"
    return "all 5 architectures round-trip"


def t_span_masking_hits_target_ratio_and_is_contiguous():
    """Span masking must (a) hide about the requested fraction and (b) actually
    produce runs, not scattered singletons. If either fails the ablation between
    iid and span masking is not testing what it claims to."""
    from barcodebert.masking import draw_mask

    torch.manual_seed(0)
    shape = (64, 512)
    for ratio in (0.15, 0.3, 0.5):
        m = draw_mask(shape, ratio, mode="span", mean_span=8)
        got = m.float().mean().item()
        assert abs(got - ratio) < 0.05, f"span coverage {got:.3f} vs target {ratio}"
        # Mean run length: count masked positions / count of run starts.
        starts = m & ~torch.nn.functional.pad(m, (1, 0))[:, :-1]
        run_len = m.sum().item() / max(1, starts.sum().item())
        assert run_len > 3.0, f"runs are too short ({run_len:.2f}); not really spans"

    iid = draw_mask(shape, 0.3, mode="iid")
    starts_iid = (iid & ~torch.nn.functional.pad(iid, (1, 0))[:, :-1]).sum().item()
    run_iid = iid.sum().item() / max(1, starts_iid)
    assert run_iid < 2.0, "iid masking should not produce long runs"


def t_mae_masked_positions_do_not_leak():
    """The decoder must not be able to read the *encoder's* output at a hidden
    position -- that is the entire point of `dec_mask_token`.

    So: perturb the encoder output, but only at hidden positions. If the mask
    substitution is doing its job, the logits at those positions cannot move at
    all. Delete the `torch.where` in hybrids.forward and this test fails.

    Run with --global-context none, because FiLM deliberately routes the pooled
    vector (which the perturbation also changes) into every position; that is a
    wanted global path, not a per-position leak, and it would mask the thing
    being tested here.
    """
    torch.manual_seed(0)
    model, _ = build_hybrid(
        _cfg(arch="convnova_gem", objective="mae", global_context="none")
    )
    model.eval()
    x, m = _batch()
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 10:20] = True
    # Match training: hidden positions carry the mask symbol (4) in the input.
    x = x.clone()
    x[mask] = 4

    real_encode = model.backbone.encode
    noise_on = {"v": False}

    def noisy_encode(seq, attention_mask=None, return_all_layers=False, aux=None):
        out = real_encode(
            seq, attention_mask=attention_mask, return_all_layers=return_all_layers, aux=aux
        )
        if not noise_on["v"]:
            return out
        feats, layers = out if return_all_layers else (out, None)
        feats = feats + 100.0 * mask.unsqueeze(-1).to(feats.dtype)
        return (feats, layers) if return_all_layers else feats

    model.backbone.encode = noisy_encode
    try:
        with torch.no_grad():
            a = model(x, attention_mask=m, mask_positions=mask)
            noise_on["v"] = True
            b = model(x, attention_mask=m, mask_positions=mask)
    finally:
        model.backbone.encode = real_encode

    d_hidden = (a.logits[mask] - b.logits[mask]).abs().max().item()
    assert torch.isfinite(a.logits).all() and torch.isfinite(b.logits).all()
    assert a.logits.shape == (x.shape[0], x.shape[1], 5)
    assert d_hidden < 1e-4, (
        f"encoder output at hidden positions reached the loss (max delta {d_hidden:.3e}); "
        "the mask-token substitution is not working"
    )
    return f"max|delta logits| at hidden positions = {d_hidden:.1e}"


def t_mae_eval_path_matches_training_zero_mask():
    """At evaluation time nothing is hidden, and encode() is called without
    mask_positions. That must be identical to passing an all-False mask -- if it
    were not, every kNN/ZSC number would come from a model state never trained."""
    torch.manual_seed(0)
    model, _ = build_hybrid(_cfg(arch="convnova_gem", objective="mae"))
    model.eval()
    x, m = _batch()
    empty = torch.zeros_like(x, dtype=torch.bool)
    with torch.no_grad():
        a = model.encode(x, m)
        b = model.encode(x, m, mask_positions=empty)
    assert torch.allclose(a, b, atol=1e-6), "eval path differs from the all-visible mask"


def t_mae_trains_encoder_and_pooling_head():
    """The MAE loss must reach both the conv stem and the pooling head; if the
    decoder absorbed everything, the embedding would never improve."""
    torch.manual_seed(0)
    model, _ = build_hybrid(_cfg(arch="convnova_gem", objective="mae"))
    x, m = _batch()
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, ::3] = True
    out = model(x, attention_mask=m, mask_positions=mask)
    loss = torch.nn.functional.cross_entropy(
        out.logits.reshape(-1, 5)[mask.reshape(-1)], x.reshape(-1)[mask.reshape(-1)]
    )
    loss.backward()
    stem = model.backbone.linear.weight.grad
    assert stem is not None and stem.abs().sum() > 0, "no gradient into the conv stem"
    p = model.pool_head.rho if hasattr(model.pool_head, "rho") else None
    assert p is not None and p.grad is not None and p.grad.abs().sum() > 0, (
        "no gradient into the GeM exponents under the MAE objective"
    )


def t_mae_checkpoint_roundtrips():
    """An MAE checkpoint must rebuild strictly from arch_config alone -- the
    extra input channel and the decoder are part of the architecture."""
    from barcodebert.hybrids import HybridConfig

    torch.manual_seed(0)
    model, arch_config = build_hybrid(_cfg(arch="convnova_gem", objective="mae"))
    assert arch_config["objective"] == "mae"
    rebuilt = ConvNovaHybrid(HybridConfig.from_dict(arch_config))
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    assert rebuilt.backbone.linear.weight.shape == model.backbone.linear.weight.shape
    assert rebuilt.backbone.linear.in_channels == 6, "validity channel missing"

    # And an MLM checkpoint must still rebuild with 5 input channels.
    mlm_model, mlm_cfg = build_hybrid(_cfg(arch="convnova_gem", objective="mlm"))
    assert mlm_cfg["objective"] == "mlm"
    assert mlm_model.backbone.linear.in_channels == 5
    assert mlm_model.decoder is None


def t_mlm_path_is_bit_identical_to_before():
    """--objective mlm must not have changed. Same input channels, no decoder,
    and iid masking still draws from torch.rand exactly as the old inline code."""
    from barcodebert.masking import draw_mask

    model, cfg = build_hybrid(_cfg(arch="convnova_gem"))
    assert model.backbone.linear.in_channels == 5
    assert model.backbone.extra_input_channels == 0
    assert model.decoder is None and model.dec_mask_token is None

    shape = (8, 64)
    torch.manual_seed(1234)
    a = draw_mask(shape, 0.3, mode="iid")
    torch.manual_seed(1234)
    b = torch.rand(shape) < 0.3
    assert torch.equal(a, b), "iid masking is no longer the original draw"


def t_diagnostics():
    from baselines.diagnostics import embedding_diagnostics

    rng = np.random.default_rng(0)
    spread = rng.normal(size=(300, 32))
    collapsed = rng.normal(size=(300, 1)) @ rng.normal(size=(1, 32))
    a = embedding_diagnostics(spread)["effective_rank"]
    b = embedding_diagnostics(collapsed)["effective_rank"]
    assert a > 5 * b, (a, b)
    return f"effective rank spread {a:.1f} vs collapsed {b:.1f}"


# --------------------------------------------------------------------------- #
# End to end
# --------------------------------------------------------------------------- #
def make_synthetic_dataset(data_dir, n_species=12, per_species=20, length=400, seed=0):
    """Tiny CANADA-1.5M-shaped CSVs, so the real CLI can be exercised."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    os.makedirs(data_dir, exist_ok=True)
    motifs = ["".join(rng.choice(list("ACGT"), size=30)) for _ in range(n_species)]

    def build(species_ids, tag):
        rows = []
        for sp in species_ids:
            for j in range(per_species):
                bg = "".join(rng.choice(list("ACGT"), size=length))
                pos = int(rng.integers(0, length - 30))
                rows.append(
                    {
                        "nucleotides": bg[:pos] + motifs[sp] + bg[pos + 30 :],
                        "species_name": f"species_{sp}",
                        # kNN builds its label vocabulary from supervised_train and
                        # applies it to unseen, so the evaluated rank must OVERLAP
                        # between the two files -- that is the real protocol
                        # (unseen species, previously seen genus).
                        "genus_name": f"genus_{sp % 3}",
                        "order_name": f"order_{sp % 2}",
                        "bin_uri": f"BIN:{sp}",
                        "processid": f"{tag}{sp}_{j}",
                        "species_index": int(sp),
                        "genus_index": int(sp % 3),
                        "dna_bin": f"BIN:{sp}",
                    }
                )
        return pd.DataFrame(rows)

    seen = list(range(n_species // 2))
    unseen = list(range(n_species // 2, n_species))
    build(seen + unseen, "P").to_csv(os.path.join(data_dir, "pre_training.csv"), index=False)
    for name, ids, tag in [
        ("supervised_train", seen, "T"),
        ("supervised_test", seen, "S"),
        ("supervised_val", seen, "V"),
        ("unseen", unseen, "U"),
    ]:
        build(ids, tag).to_csv(os.path.join(data_dir, f"{name}.csv"), index=False)
    return data_dir


def run_e2e(archs):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tmp = tempfile.mkdtemp(prefix="cnb_smoke_")
    data_dir = make_synthetic_dataset(os.path.join(tmp, "data"))
    env = {**os.environ, "PYTHONPATH": root}

    # One MAE arm, so the CLI plumbing the unit tests cannot reach -- the
    # **extra kwarg, --subsample / _AttrSubset under a real DataLoader, span
    # masking end to end -- is actually executed once.
    specs = [(a, []) for a in archs]
    if "convnova_gem" in archs:
        specs.append(
            (
                "convnova_gem",
                ["--objective=mae", "--mask-mode=span", "--mask-mean-span=8", "--subsample=120"],
            )
        )

    for run_idx, (arch, extra_flags) in enumerate(specs):
        tag = arch if not extra_flags else f"{arch}_mae"
        ckpt = os.path.join(tmp, tag, "checkpoint.pt")
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        pre = [
            sys.executable, "-m", "barcodebert.pretraining",
            "--dataset=CANADA-1.5M", f"--data_dir={data_dir}", "--tokenizer=nucleotide",
            f"--arch={arch}", "--max-len=400", "--hidden-dim=32", "--num-cnn-stacks=1",
            "--batch-size=16", "--epochs=1", "--mask-ratio=0.3", "--seq-loss=vicreg",
            "--proj-hidden-dim=32", "--proj-out-dim=32", "--proj-layers=2",
            "--n-latents=4", "--former-layers=1", "--no-cuda", "--disable-wandb",
            f"--checkpoint={ckpt}", *extra_flags,
        ]
        knn = [
            sys.executable, "baselines/knn_probing.py",
            "--dataset=CANADA-1.5M", f"--data-dir={data_dir}", "--backbone=ConvNova",
            f"--pretrained_checkpoint={ckpt}", "--taxon=genus", "--pooling=auto",
            "--disable-wandb",
        ]
        for cmd in (pre, knn):
            print("\n$ " + " ".join(cmd), flush=True)
            if subprocess.run(cmd, cwd=root, env=env).returncode != 0:
                _failures.append((f"e2e:{tag}", RuntimeError("non-zero exit")))
                print(f"{FAIL} end-to-end failed for {tag}")
                return
        print(f"{PASS} end-to-end pretrain + kNN for {tag}")


def run_e2e_ddp(nproc=2):
    """Two-process DDP pretraining on CPU (gloo) through torchrun.

    Catches the multi-GPU-only failures a single-process run cannot: collective
    ops that do not exist on a backend, ranks disagreeing about output paths,
    DDP reducer errors from outputs that no loss term reads, and checkpoints
    that only load back into a DDP wrapper.
    """
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    tmp = tempfile.mkdtemp(prefix="cnb_ddp_")
    data_dir = make_synthetic_dataset(os.path.join(tmp, "data"))
    env = {**os.environ, "PYTHONPATH": root, "OMP_NUM_THREADS": "1"}
    base = [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
        "-m", "barcodebert.pretraining",
        "--dataset=CANADA-1.5M", f"--data_dir={data_dir}", "--tokenizer=nucleotide",
        "--max-len=400", "--hidden-dim=32", "--num-cnn-stacks=1", "--batch-size=8",
        "--epochs=1", "--mask-ratio=0.5", "--no-cuda", "--disable-wandb", "--cpu-workers=0",
    ]
    specs = {
        "gem_film_mae_span": ["--arch=convnova_gem", "--objective=mae", "--mask-mode=span"],
        "gem_nofilm_mlm": ["--arch=convnova_gem", "--global-context=none"],
        "gem_film_vicreg": ["--arch=convnova_gem", "--seq-loss=vicreg", "--proj-hidden-dim=32",
                            "--proj-out-dim=32", "--proj-layers=2"],
    }
    for tag, flags in specs.items():
        ckpt = os.path.join(tmp, tag, "checkpoint.pt")
        cmd = base + flags + [f"--checkpoint={ckpt}"]
        print("\n$ " + " ".join(cmd), flush=True)
        if subprocess.run(cmd, cwd=root, env=env).returncode != 0 or not os.path.isfile(ckpt):
            _failures.append((f"e2e-ddp:{tag}", RuntimeError("non-zero exit or no checkpoint")))
            print(f"{FAIL} DDP pretraining failed for {tag}")
            continue
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        if any(k.startswith("module.") for k in ck["model"]):
            _failures.append((f"e2e-ddp:{tag}", RuntimeError("checkpoint saved the DDP wrapper")))
            print(f"{FAIL} {tag}: checkpoint keys carry a 'module.' prefix")
            continue
        print(f"{PASS} {nproc}-process DDP pretrain for {tag}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--e2e",
        action="store_true",
        help="Also run tiny CLI jobs on synthetic data (uses --no-cuda; ~1 min per arch).",
    )
    ap.add_argument(
        "--e2e-archs",
        default="convnova,convnova_gem",
        help="Comma-separated archs for --e2e. Default: %(default)s",
    )
    ap.add_argument(
        "--e2e-ddp",
        action="store_true",
        help="Also run 2-process DDP pretraining through torchrun on CPU (gloo; ~1 min).",
    )
    args = ap.parse_args()

    print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}\n")

    print("Pooling heads")
    check("every head returns the right shape and is finite", t_pool_shapes)
    check("no head lets padding into the embedding", t_pool_ignores_padding)
    check("GeM spans mean <-> max", t_gem_interpolates_mean_and_max)
    check("GeM exponent receives gradient", t_gem_is_learnable)

    print("\nArchitectures")
    check("all architectures build and forward", t_all_archs_build_and_forward)
    check("encode()/pool() contract holds", t_encode_pool_contract)
    check("--arch convnova is still the plain baseline", t_baseline_is_untouched)
    check("MLM alone trains the pooling head", t_mlm_trains_the_pooling_head)
    check("global-context conditioning starts near identity", t_context_starts_near_identity)
    check("transformer blocks mask padding", t_former_uses_attention_mask)
    check("pyramid head reads several depths", t_pyramid_reads_multiple_depths)

    print("\nObjective, precision, checkpoints")
    check("sequence loss reaches the conv stem", t_seq_loss_reaches_encoder)
    check("mixed-precision numerics", t_amp_numerics)
    check("checkpoints round-trip per architecture", t_checkpoint_roundtrip)
    check("embedding diagnostics detect collapse", t_diagnostics)

    print("\nMAE objective and span masking")
    check("--objective mlm is unchanged", t_mlm_path_is_bit_identical_to_before)
    check("span masking hits its ratio and makes runs", t_span_masking_hits_target_ratio_and_is_contiguous)
    check("MAE mask token blocks the leak path", t_mae_masked_positions_do_not_leak)
    check("MAE eval path == all-visible mask", t_mae_eval_path_matches_training_zero_mask)
    check("MAE loss reaches stem and pooling head", t_mae_trains_encoder_and_pooling_head)
    check("MAE checkpoints round-trip", t_mae_checkpoint_roundtrips)

    if args.e2e:
        print("\nEnd-to-end (synthetic data, CPU)")
        run_e2e([a.strip() for a in args.e2e_archs.split(",") if a.strip()])

    if args.e2e_ddp:
        print("\nEnd-to-end DDP (2 processes, CPU/gloo)")
        run_e2e_ddp()

    print()
    if _failures:
        print(f"{len(_failures)} check(s) FAILED:")
        for name, exc in _failures:
            print(f"  - {name}: {type(exc).__name__}: {exc}")
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
