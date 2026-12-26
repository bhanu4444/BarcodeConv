"""
embedders.py
------------
Wrapper classes for embedding sequences with pretrained DNA language models using a common interface.
The wrapper classes handle loading the models and tokenizers, and embedding the sequences. As far as possible,
models are downloaded automatically.
They also handle removal of special tokens, and optionally upsample the embeddings to the original sequence length.

Embedders can be used as follows. Please check the individual classes for more details on the arguments.

``embedder = EmbedderClass(model_name, some_additional_config_argument=6)``

``embedding = embedder(sequence, remove_special_tokens=True, upsample_embeddings=True)``

"""

# Adapted from https://github.com/frederikkemarin/BEND/blob/main/bend/models/dnabert2_padding.py
# Which was adapted from https://github.com/HazyResearch/flash-attention/blob/main/flash_attn/bert_padding.py
# Which was adapted from:
# https://github.com/mlcommons/training_results_v1.1/blob/main/NVIDIA/benchmarks/bert/implementations/pytorch/padding.py


import os
import urllib
from functools import partial
from typing import Iterable, List

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import (
    AutoModel,
    AutoModelForMaskedLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertModel,
    BertTokenizer,
    logging,
)

from barcodebert.io import load_old_pretrained_model, load_pretrained_model

from .models.dnabert2 import BertModel as DNABert2BertModel

logging.set_verbosity_error()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class BaseEmbedder:
    """Base class for embedders.
    All embedders should inherit from this class.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the embedder. Calls `load_model` with the given arguments."""
        self.load_model(*args, **kwargs)

    def load_model(self, *args, **kwargs):
        """Load the model. Should be implemented by the inheriting class."""
        raise NotImplementedError

    def embed(self, sequences: str, *args, **kwargs):
        """Embed a sequence. Should be implemented by the inheriting class."""
        raise NotImplementedError

    def __call__(self, sequence: str, *args, **kwargs):
        """Embed a single sequence. Calls `embed` with the given arguments."""
        return self.embed([sequence], *args, disable_tqdm=True, **kwargs)[0]


# DNABERT https://doi.org/10.1093/bioinformatics/btab083
# Download from https://github.com/jerryji1993/DNABERT


class DNABertEmbedder(BaseEmbedder):
    """Embed using the DNABert model https://doi.org/10.1093/bioinformatics/btab083"""

    def load_model(self, model_path: str = "../../external-models/DNABERT/", kmer: int = 6, **kwargs):
        """Load the DNABert model."""

        dnabert_path = model_path

        if not os.path.exists(dnabert_path):
            print(
                f"Path {dnabert_path} does not exists, check if the wrong path was given. \
                  If not download from https://github.com/jerryji1993/DNABERT"
            )

        config = BertConfig.from_pretrained(dnabert_path)
        self.tokenizer = BertTokenizer.from_pretrained(dnabert_path)
        self.model = BertModel.from_pretrained(dnabert_path, config=config)
        self.model.to(device)

        self.kmer = kmer

    def embed(
        self,
        sequences: List[str],
        disable_tqdm: bool = False,
        remove_special_tokens: bool = True,
        upsample_embeddings: bool = False,
    ):
        """Embed a list of sequences."""
        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for sequence in tqdm(sequences, disable=disable_tqdm):
                sequence = [sequence]
                kmers = self._seq2kmer_batch(sequence, self.kmer)
                model_input = self.tokenizer.batch_encode_plus(
                    kmers,
                    add_special_tokens=True,
                    padding="max_length",
                    max_length=len(sequence[0]) + 2,
                    return_tensors="pt",
                )["input_ids"]

                if model_input.shape[1] > 512:
                    model_input = torch.split(model_input, 512, dim=1)
                    output = []
                    for chunk in model_input:
                        output.append(self.model(chunk.to(device))[0].detach().cpu())
                    output = torch.cat(output, dim=1).numpy()
                else:
                    output = self.model(model_input.to(device))[0].detach().cpu().numpy()
                embedding = output

                if upsample_embeddings:
                    embedding = self._repeat_embedding_vectors(embedding)

                embeddings.append(embedding[:, 1:-1] if remove_special_tokens else embedding)

        return embeddings

    @staticmethod
    def _seq2kmer(seq, k):
        """Convert original sequence to kmers"""
        kmer = [seq[x : x + k] for x in range(len(seq) + 1 - k)]
        kmers = " ".join(kmer)
        return kmers

    def _seq2kmer_batch(self, batch, k=3, step_size=1, kmerise=True):
        return list(map(partial(self._seq2kmer, k=k), batch))

    def _repeat_embedding_vectors(self, embeddings: np.ndarray, has_special_tokens: bool = True):
        """Repeat embeddings at sequence edges to match input length"""
        if has_special_tokens:
            cls_vector = embeddings[:, [0]]
            sep_vector = embeddings[:, [-1]]
            embeddings = embeddings[:, 1:-1]

        # repeat first and last embedding
        if self.kmer == 3:
            embeddings = np.concatenate([embeddings[:, [0]], embeddings, embeddings[:, [-1]]], axis=1)
        elif self.kmer == 4:
            embeddings = np.concatenate(
                [embeddings[:, [0]], embeddings, embeddings[:, [-1]], embeddings[:, [-1]]], axis=1
            )
        elif self.kmer == 5:
            embeddings = np.concatenate(
                [embeddings[:, [0]], embeddings, embeddings[:, [0]], embeddings[:, [-1]], embeddings[:, [-1]]], axis=1
            )
        elif self.kmer == 6:
            embeddings = np.concatenate(
                [
                    embeddings[:, [0]],
                    embeddings,
                    embeddings[:, [0]],
                    embeddings[:, [-1]],
                    embeddings[:, [-1]],
                    embeddings[:, [-1]],
                ],
                axis=1,
            )

        if has_special_tokens:
            embeddings = np.concatenate([cls_vector, embeddings, sep_vector], axis=1)

        return embeddings


# https://www.biorxiv.org/content/10.1101/2023.01.11.523679v2.full
class NucleotideTransformerEmbedder(BaseEmbedder):
    """Embed using the Nucleotide Transformer (NT) model."""

    def load_model(self, model_name, **kwargs):
        """Load the Nucleotide Transformer (NT) model."""

        # Get pretrained model
        if "v2" in model_name:
            self.model = AutoModelForMaskedLM.from_pretrained(model_name, trust_remote_code=True)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.max_seq_len = 12282  # "model_max_length": 2048, --> 12,288
            self.max_tokens = 2048
            self.v2 = True
        else:
            self.model = AutoModel.from_pretrained(model_name)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.max_seq_len = 5994  # "model_max_length": 1000, 6-mer --> 6000
            self.max_tokens = 1000
            self.v2 = False
        self.model.to(device)

    def embed(
        self,
        sequences: List[str],
        disable_tqdm: bool = False,
        remove_special_tokens: bool = True,
        upsample_embeddings: bool = False,
    ):
        """Embed sequences using the Nucleotide Transformer (NT) model."""

        self.model.eval()
        embeddings = []

        with torch.no_grad():
            for _n, s in enumerate(tqdm(sequences, disable=disable_tqdm)):
                s_chunks = [
                    s[chunk : chunk + self.max_seq_len] for chunk in range(0, len(s), self.max_seq_len)
                ]  # split into chunks
                embedded_seq = []
                for _n_chunk, chunk in enumerate(s_chunks):  # embed each chunk
                    tokens_ids = self.tokenizer(chunk, return_tensors="pt")["input_ids"].int().to(device)
                    if len(tokens_ids[0]) > self.max_tokens:  # too long to fit into the model
                        split = torch.split(tokens_ids, self.max_tokens, dim=-1)
                        if self.v2:
                            outs = [
                                self.model(item, output_hidden_states=True)["hidden_states"][-1].detach().cpu().numpy()
                                for item in split
                            ]
                        else:
                            outs = [self.model(item)["last_hidden_state"].detach().cpu().numpy() for item in split]
                        outs = np.concatenate(outs, axis=1)
                    else:
                        if self.v2:
                            outs = (
                                self.model(tokens_ids, output_hidden_states=True)["hidden_states"][-1]
                                .detach()
                                .cpu()
                                .numpy()
                            )
                        else:
                            outs = (
                                self.model(tokens_ids)["last_hidden_state"].detach().cpu().numpy()
                            )  # get last hidden state

                    if upsample_embeddings:
                        outs = self._repeat_embedding_vectors(self.tokenizer.convert_ids_to_tokens(tokens_ids[0]), outs)
                    embedded_seq.append(outs[:, 1:] if remove_special_tokens else outs)
                embeddings.append(np.concatenate(embedded_seq, axis=1))

        return embeddings

    @staticmethod
    def _repeat_embedding_vectors(tokens: Iterable[str], embeddings: np.ndarray, has_special_tokens: bool = True):
        """
        Nucleotide transformer uses 6-mer embedding, but single-embedding for remaining nucleotides.
        """
        assert len(tokens) == embeddings.shape[1], "Number of tokens and embeddings must match."
        new_embeddings = []
        for idx, token in enumerate(tokens):

            if has_special_tokens and idx == 0:
                new_embeddings.append(embeddings[:, [idx]])  # (1, hidden_dim)
                continue
            token_embedding = embeddings[:, [idx]]  # (1, hidden_dim)
            new_embeddings.extend([token_embedding] * len(token))

        # list of (1,1, 768) arrays
        new_embeddings = np.concatenate(new_embeddings, axis=1)
        return new_embeddings


class HyenaDNAEmbedder(BaseEmbedder):
    """Embed using the HyenaDNA model https://arxiv.org/abs/2306.15794"""

    def load_model(self, model_checkpoint="LongSafari/hyenadna-tiny-1k-seqlen-hf", max_length=1024, **kwargs):
        """Load the HyenaDNA model."""
        model = AutoModelForSequenceClassification.from_pretrained(
            model_checkpoint,
            trust_remote_code=True,
        )
        model = model.base_model
        model.to(device)
        self.model = model
        # Chunk size used by embed(). Previously unset, which raised
        # AttributeError on the first call.
        self.max_length = max_length

        # create tokenizer - NOTE this adds CLS and SEP tokens when add_special_tokens=False
        self.tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, trust_remote_code=True)

    def embed(
        self,
        sequences: List[str],
        disable_tqdm: bool = False,
        remove_special_tokens: bool = True,
        upsample_embeddings: bool = False,
    ):
        """Embeds a list of sequences using the HyenaDNA model."""

        embeddings = []
        with torch.inference_mode():
            for s in tqdm(sequences, disable=disable_tqdm):
                chunks = [
                    s[chunk : chunk + self.max_length] for chunk in range(0, len(s), self.max_length)
                ]  # split into chunks
                embedded_chunks = []
                for _n_chunk, chunk in enumerate(chunks):
                    tok_seq = self.tokenizer(chunk)  # adds CLS and SEP tokens
                    tok_seq = tok_seq["input_ids"]  # grab ids

                    # place on device, convert to tensor
                    tok_seq = torch.LongTensor(tok_seq).unsqueeze(0)  # unsqueeze for batch dim
                    tok_seq = tok_seq.to(device)

                    output = self.model(tok_seq)
                    if remove_special_tokens:
                        output = output[:, 1:-1]

                    embedded_chunks.append(output.detach().cpu().numpy())

                embedding = np.concatenate(embedded_chunks, axis=1)

                embeddings.append(embedding)

        return embeddings


class DNABert2Embedder(BaseEmbedder):
    """
    Embed using the DNABERT2 model https://arxiv.org/pdf/2306.15006.pdf
    """

    def load_model(self, model_name="zhihan1996/DNABERT-2-117M", **kwargs):
        """Load the DNABERT2 model."""

        # keep the source in this repo to avoid using flash attn.
        self.model = DNABert2BertModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(device)

        # https://github.com/Zhihan1996/DNABERT_2/issues/2
        self.max_length = 10000  # nucleotides.

    def embed(
        self,
        sequences: List[str],
        disable_tqdm: bool = False,
        remove_special_tokens: bool = True,
        upsample_embeddings: bool = False,
    ):
        """Embeds a list sequences using the DNABERT2 model."""

        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for sequence in tqdm(sequences, disable=disable_tqdm):

                chunks = [
                    sequence[chunk : chunk + self.max_length] for chunk in range(0, len(sequence), self.max_length)
                ]  # split into chunks

                embedded_chunks = []
                for n_chunk, chunk in enumerate(chunks):

                    input_ids = self.tokenizer(
                        chunk, return_tensors="pt", return_attention_mask=False, return_token_type_ids=False
                    )["input_ids"]
                    output = self.model(input_ids.to(device))[0].detach().cpu().numpy()

                    if upsample_embeddings:
                        output = self._repeat_embedding_vectors(
                            self.tokenizer.convert_ids_to_tokens(input_ids[0]), output
                        )

                    # for intermediate chunks the special tokens need to go.
                    # if we only have 1 chunk, keep them for now.
                    if len(chunks) != 1:
                        if n_chunk == 0:
                            output = output[:, :-1]  # no SEP
                        elif n_chunk == len(chunks) - 1:
                            output = output[:, 1:]  # no CLS
                        else:
                            output = output[:, 1:-1]  # no CLS and no SEP

                    embedded_chunks.append(output)

                embedding = np.concatenate(embedded_chunks, axis=1)

                if remove_special_tokens:
                    embedding = embedding[:, 1:-1]

                embeddings.append(embedding)

        return embeddings

    @staticmethod
    def _repeat_embedding_vectors(tokens: Iterable[str], embeddings: np.ndarray, has_special_tokens: bool = True):
        """
        Byte-pair encoding merges a variable number of letters into one token.
        We need to repeat each token's embedding vector for each letter in the token.
        """
        assert len(tokens) == embeddings.shape[1], "Number of tokens and embeddings must match."
        new_embeddings = []
        for idx, token in enumerate(tokens):

            if has_special_tokens and (idx == 0 or idx == len(tokens) - 1):
                new_embeddings.append(embeddings[:, [idx]])  # (1, 768)
                continue
            token_embedding = embeddings[:, [idx]]  # (1, 768)
            if token == "[UNK]":
                new_embeddings.extend([token_embedding])
            else:
                new_embeddings.extend([token_embedding] * len(token))

        # list of (1,1, 768) arrays
        new_embeddings = np.concatenate(new_embeddings, axis=1)
        return new_embeddings


class DNABertSEmbedder(BaseEmbedder):
    """
    Embed using the DNABERT-S model https://arxiv.org/abs/2402.08777
    """

    def load_model(self, model_name="zhihan1996/DNABERT-S", **kwargs):
        """Load the DNABERT-S model."""

        # keep the source in this repo to avoid using flash attn.
        self.model = DNABert2BertModel.from_pretrained(model_name)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model.to(device)

        # https://github.com/Zhihan1996/DNABERT_2/issues/2
        self.max_length = 10000  # nucleotides.

    def embed(
        self,
        sequences: List[str],
        disable_tqdm: bool = False,
        remove_special_tokens: bool = True,
        upsample_embeddings: bool = False,
    ):
        """Embeds a list sequences using the DNABERT-S model."""
        self.model.eval()
        embeddings = []
        with torch.no_grad():
            for sequence in tqdm(sequences, disable=disable_tqdm):

                chunks = [
                    sequence[chunk : chunk + self.max_length] for chunk in range(0, len(sequence), self.max_length)
                ]  # split into chunks

                embedded_chunks = []
                for n_chunk, chunk in enumerate(chunks):

                    input_ids = self.tokenizer(
                        chunk, return_tensors="pt", return_attention_mask=False, return_token_type_ids=False
                    )["input_ids"]
                    output = self.model(input_ids.to(device))[0].detach().cpu().numpy()

                    if upsample_embeddings:
                        output = self._repeat_embedding_vectors(
                            self.tokenizer.convert_ids_to_tokens(input_ids[0]), output
                        )

                    # for intermediate chunks the special tokens need to go.
                    # if we only have 1 chunk, keep them for now.
                    if len(chunks) != 1:
                        if n_chunk == 0:
                            output = output[:, :-1]  # no SEP
                        elif n_chunk == len(chunks) - 1:
                            output = output[:, 1:]  # no CLS
                        else:
                            output = output[:, 1:-1]  # no CLS and no SEP

                    embedded_chunks.append(output)

                embedding = np.concatenate(embedded_chunks, axis=1)

                if remove_special_tokens:
                    embedding = embedding[:, 1:-1]

                embeddings.append(embedding)

        return embeddings

    @staticmethod
    def _repeat_embedding_vectors(tokens: Iterable[str], embeddings: np.ndarray, has_special_tokens: bool = True):
        """
        Byte-pair encoding merges a variable number of letters into one token.
        We need to repeat each token's embedding vector for each letter in the token.
        """
        assert len(tokens) == embeddings.shape[1], "Number of tokens and embeddings must match."
        new_embeddings = []
        for idx, token in enumerate(tokens):

            if has_special_tokens and (idx == 0 or idx == len(tokens) - 1):
                new_embeddings.append(embeddings[:, [idx]])  # (1, 768)
                continue
            token_embedding = embeddings[:, [idx]]  # (1, 768)
            if token == "[UNK]":
                new_embeddings.extend([token_embedding])
            else:
                new_embeddings.extend([token_embedding] * len(token))

        # list of (1,1, 768) arrays
        new_embeddings = np.concatenate(new_embeddings, axis=1)
        return new_embeddings


class BarcodeBERTEmbedder(BaseEmbedder):
    """
    Embed using the BarcodeBERT model.
    """

    def load_model(self, checkpoint_path=None, from_paper=False, k_mer=8, n_heads=4, n_layers=4, **kwargs):
        """Load a pretrained model; it can be downloaded or come from a checkpoint file."""

        ckpt = None
        if checkpoint_path:
            print(f"\nLoading model from {checkpoint_path}")
            if not from_paper:
                model, ckpt = load_pretrained_model(checkpoint_path, device=device)
            else:
                model = load_old_pretrained_model(checkpoint_path, k_mer, device=device)

        else:
            arch = f"{k_mer}_{n_heads}_{n_layers}"

            available_archs = {
                "4_12_12": "https://vault.cs.uwaterloo.ca/s/5XdqgegTC6xe2yQ/download/new_model_4.pth",
                "5_12_12": "https://vault.cs.uwaterloo.ca/s/Cb6yzBpPdHQzjzg/download/new_model_5.pth",
                "6_12_12": "https://vault.cs.uwaterloo.ca/s/GCfZdeZEDCcdSNf/download/new_model_6.pth",
            }

            if from_paper:
                print(f"Checkpoint PATH not provided, searching for model {arch} in pretrained_models/")
                if not os.path.isdir("pretrained_models/"):
                    os.mkdir("pretrained_models")

                if not os.path.exists(f"pretrained_models/{arch}.pt"):
                    # download model from the server
                    urllib.request.urlretrieve(available_archs[arch], filename=f"pretrained_models/{arch}.pt")

                checkpoint_path = f"pretrained_models/{arch}.pt"
                model = load_old_pretrained_model(checkpoint_path, k_mer, device=device)

            else:
                # Load the model
                model = AutoModel.from_pretrained("bioscan-ml/BarcodeBERT", trust_remote_code=True)

        self.model = model
        self.model.to(device)

        # Load the tokenizer
        tokenizer = AutoTokenizer.from_pretrained("bioscan-ml/BarcodeBERT", trust_remote_code=True)
        self.tokenizer = tokenizer


# =============================================================================
# ConvNova family embedder (baseline + every hybrid)
# =============================================================================

from barcodebert.datasets import NucleotideTokenizer
from barcodebert.hybrids import ConvNovaHybrid, HybridConfig


class ConvNovaEmbedder(BaseEmbedder):
    """Loads any ConvNova-family checkpoint and exposes it to the eval scripts.

    One class covers ``convnova`` and every ``convnova_*`` hybrid, because the
    checkpoint is self-describing: pretraining stores ``arch`` and
    ``arch_config`` alongside the weights, so the architecture is rebuilt from
    the file rather than from command-line flags. That makes it impossible to
    evaluate a checkpoint under the wrong architecture, and means the same
    ``--backbone ConvNova`` works for all five models.

    Exposes
    -------
    model : ConvNovaHybrid
        With ``.encode(input_ids, attention_mask)`` and
        ``.pool(features, attention_mask)``.
    tokenizer : NucleotideTokenizer
    hidden_size : int
        Width of the token features.
    embedding_dim : int
        Width of the sequence embedding the model's own pooling head produces.
    """

    def load_model(self, checkpoint_path=None, **kwargs):
        if not checkpoint_path:
            raise ValueError(
                "ConvNovaEmbedder requires --pretrained-checkpoint: there is no "
                "published ConvNova barcode model to fall back to."
            )

        try:
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        except TypeError:  # torch < 2.0
            ckpt = torch.load(checkpoint_path, map_location=device)

        train_cfg = ckpt.get("config", None)
        arch = ckpt.get("arch", None) or getattr(train_cfg, "arch", "convnova")
        arch_config = ckpt.get("arch_config", None)

        if arch_config is not None:
            hybrid_config = HybridConfig.from_dict(arch_config)
        else:
            # Checkpoint written before architectures were self-describing.
            # Reconstruct from the training config, which is always stored.
            print(
                "Checkpoint has no 'arch_config'; rebuilding from the training "
                "config (this is an older checkpoint)."
            )
            hybrid_config = HybridConfig(
                arch=str(arch).lower(),
                hidden_dim=int(getattr(train_cfg, "hidden_dim", 256)),
                num_cnn_stacks=int(getattr(train_cfg, "num_cnn_stacks", 2)),
                dropout=float(getattr(train_cfg, "dropout", 0.1)),
                pool="mean",
                global_context="none",
            )

        self.model = ConvNovaHybrid(hybrid_config)

        state_dict = ckpt["model"]
        # Checkpoints written under DataParallel/DDP carry a "module." prefix.
        if any(k.startswith("module.") for k in state_dict):
            state_dict = {
                (k[len("module."):] if k.startswith("module.") else k): v
                for k, v in state_dict.items()
            }

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        # A pre-hybrid ConvNova checkpoint carries `model.<...>` keys from the
        # old wrapper and an `out_linear` that lived inside the backbone; those
        # are remapped rather than silently dropped.
        if missing or unexpected:
            remapped = {}
            for k, v in state_dict.items():
                nk = k
                if nk.startswith("model."):
                    nk = nk[len("model."):]
                if nk.startswith("out_linear."):
                    remapped[nk] = v
                else:
                    remapped["backbone." + nk if not nk.startswith("backbone.") else nk] = v
            missing2, unexpected2 = self.model.load_state_dict(remapped, strict=False)
            if len(missing2) < len(missing):
                missing, unexpected = missing2, unexpected2
        if missing:
            print(f"WARNING: {len(missing)} parameters were not found in the checkpoint.")
            print("  first few:", missing[:8])
        if unexpected:
            print(f"WARNING: {len(unexpected)} checkpoint tensors were not used.")
            print("  first few:", unexpected[:8])

        self.model.to(device)
        self.model.eval()

        max_len = int(getattr(train_cfg, "max_len", 660) or 660)
        self.tokenizer = NucleotideTokenizer(padding=True, max_len=max_len)

        self.hidden_size = self.model.hidden_size
        self.embedding_dim = self.model.embedding_dim
        self.arch = hybrid_config.arch
        self.name = "ConvNova"
        # Distinguishes cached embeddings between checkpoints (see
        # baselines/datasets.py). Without it a sweep silently reuses one file.
        self.cache_tag = "__" + os.path.splitext(os.path.basename(checkpoint_path))[0][:40]

        print(f"Loaded '{hybrid_config.arch}' checkpoint from {checkpoint_path}")
        print(f"  pooling head ........... {hybrid_config.pool}")
        print(f"  global context ......... {hybrid_config.global_context}")
        print(f"  token feature width .... {self.hidden_size}")
        print(f"  sequence embed width ... {self.embedding_dim}")
        print(f"  tokenizer max_len ...... {max_len}", flush=True)

    def embed(self, sequences, disable_tqdm=False, **kwargs):
        embeddings = []
        self.model.eval()
        with torch.no_grad():
            for sequence in tqdm(sequences, disable=disable_tqdm):
                ids, mask = self.tokenizer(sequence)
                ids = ids.unsqueeze(0).to(device)
                mask = mask.unsqueeze(0).to(device)
                embeddings.append(self.model.encode(ids, mask).cpu().numpy())
        return embeddings
