"""
Model construction for pretraining.

One entry point, :func:`build_model`, maps ``--arch`` to a module plus a
serializable description of it. The description is written into the checkpoint,
so every downstream script rebuilds the exact architecture without being told
which flags produced it.

Architectures
-------------
``transformer``
    The original BarcodeBERT: ``BertForTokenClassification`` over k-mer tokens.
``convnova``
    The ConvNova baseline, unchanged, with masked mean-pooling as its readout.
``convnova_gem``
    ConvNova + a learnable generalized-mean pooling head.
``convnova_former``
    ConvNova + RoPE/RMSNorm/SwiGLU transformer blocks + GeM pooling.
``convnova_perceiver``
    ConvNova + learned latent cross-attention pooling.
``convnova_pyramid``
    ConvNova + multi-scale GeM pooling across encoder depths.

See :mod:`barcodebert.hybrids` and :mod:`barcodebert.pooling` for what each
piece does and why.
"""

from transformers import BertConfig, BertForTokenClassification

from barcodebert.hybrids import ARCHS as HYBRID_ARCHS
from barcodebert.hybrids import build_hybrid

ARCHITECTURES = ("transformer",) + tuple(sorted(HYBRID_ARCHS))


def build_model(config, dataset):
    """Build the pretraining model for ``config.arch``.

    Parameters
    ----------
    config : argparse.Namespace
        The experiment configuration.
    dataset : barcodebert.datasets.DNADataset
        Used only for ``vocab_size`` (the transformer path).

    Returns
    -------
    model : torch.nn.Module
    metadata : dict
        ``{"type", "bert_config", "arch_config"}``. ``arch_config`` is a plain
        dict and is what makes a checkpoint self-describing.
    """
    arch = config.arch.lower()

    if arch == "transformer":
        bert_config = BertConfig(
            vocab_size=dataset.vocab_size,
            num_hidden_layers=config.n_layers,
            num_attention_heads=config.n_heads,
            num_labels=4**config.k_mer,
            output_hidden_states=True,
            max_position_embeddings=max(512, (1536 + config.stride - 1) // config.stride),
        )
        model = BertForTokenClassification(bert_config)
        return model, {
            "type": "transformer",
            "bert_config": bert_config,
            "arch_config": bert_config.to_dict(),
        }

    if arch in HYBRID_ARCHS:
        model, arch_config = build_hybrid(config)
        return model, {"type": arch, "bert_config": None, "arch_config": arch_config}

    raise ValueError(
        f"Unknown architecture: {config.arch}. Choose one of {', '.join(ARCHITECTURES)}."
    )
