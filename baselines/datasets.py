"""
Datasets.
"""

import os
import pickle

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm


class DNADataset(Dataset):
    def __init__(
        self,
        file_path,
        embedder,
        randomize_offset=False,
        max_length=660,
        dataset_format="CANADA-1.5M",
        target="species",
    ):
        self.randomize_offset = randomize_offset

        df = pd.read_csv(file_path, sep="\t" if file_path.endswith(".tsv") else ",")
        self.barcodes = df["nucleotides"].to_list()

        self.tokenizer = embedder.tokenizer
        self.backbone_name = embedder.name
        self.max_len = max_length
        self.dataset_format = dataset_format
        self.target = target

        if dataset_format == "CANADA-1.5M":
            if target not in ["processid", "bin_uri"]:
                target += "_name"
                self.labels, self.label_set = pd.factorize(df[target], sort=True)
            else:
                self.labels = df[target].fillna("").to_list()
                self.label_set = set(self.labels)

            self.num_labels = len(self.label_set)
        else:
            self.num_labels = 22_622
            if target not in ["processid", "dna_bin"]:
                target += "_index"
            self.ids = df[target].fillna("").to_list()
            self.labels = self.ids

    def __len__(self):
        return len(self.barcodes)

    def __getitem__(self, idx):
        if self.randomize_offset:
            offset = torch.randint(self.k_mer, (1,)).item()
        else:
            offset = 0

        x = self.barcodes[idx]
        if len(x) > self.max_len:
            x = x[
                offset : self.max_len + offset
            ]  # Truncate, but do not force the max_len, let the model tokenize handle it.

        if self.backbone_name == "BarcodeBERT":
            encoding_info = self.tokenizer(x, return_tensors="pt", padding=True)

            processed_barcode = encoding_info["input_ids"]
            att_mask = encoding_info["attention_mask"]

        elif self.backbone_name == "ConvNova":

            processed_barcode, att_mask = self.tokenizer(x)

            processed_barcode = processed_barcode.unsqueeze(0)
            att_mask = att_mask.unsqueeze(0)

        elif self.backbone_name == "Hyena_DNA":
            encoding_info = self.tokenizer(
                x,
                return_tensors="pt",
                return_attention_mask=True,
                padding="max_length",
                add_special_tokens=True,
            )

            processed_barcode = encoding_info["input_ids"]
            att_mask = encoding_info["attention_mask"]

        elif self.backbone_name == "DNABERT":
            k = 6
            kmer = [x[i : i + k] for i in range(len(x) + 1 - k)]
            kmers = " ".join(kmer)
            encoding_info = self.tokenizer.encode_plus(
                kmers,
                sentence_b=None,
                return_tensors="pt",
                add_special_tokens=False,
                padding="max_length",
                max_length=512,
                return_attention_mask=True,
                truncation=True,
            )
            processed_barcode = encoding_info["input_ids"]
            att_mask = encoding_info["attention_mask"]

        else:
            # Hugging Face tokenizers (NT, DNABERT-2, DNABERT-S) return a
            # BatchEncoding; the nucleotide tokenizer returns a plain
            # (input_ids, attention_mask) tuple.
            encoding_info = self.tokenizer(
                x,
                return_tensors="pt",
                return_attention_mask=True,
                padding="max_length",
            )
            processed_barcode = encoding_info["input_ids"]
            att_mask = encoding_info["attention_mask"]

        if self.target not in ["processid", "bin_uri", "dna_bin"]:
            label = torch.tensor(self.labels[idx], dtype=torch.int64)
        else:
            label = self.labels[idx]

        return processed_barcode, label, att_mask


def representations_from_df(
    filename,
    embedder,
    batch_size=128,
    save_embeddings=False,
    load_embeddings=False,
    dataset="BIOSCAN-5M",
    embeddings_folder="embeddings/",
    target="species",
    pooling="mean",
):

    # create embeddings folder
    if save_embeddings:
        try:
            os.makedirs(f"{embeddings_folder}/{dataset}", exist_ok=True)
        except OSError as exc:
            print(f"Cannot create '{embeddings_folder}' ({exc.strerror}); caching disabled.")
            save_embeddings = False

    backbone = embedder.name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"Calculating  {dataset} embeddings using {backbone}")

    # create a folder for a specific backbone within embeddings

    if save_embeddings or load_embeddings:
        embeddings_path = f"{embeddings_folder}/{dataset}"
        backbone_folder = os.path.join(embeddings_path, backbone)
        try:
            os.makedirs(backbone_folder, exist_ok=True)
        except OSError as exc:
            if load_embeddings:
                raise
            print(f"Cannot create '{backbone_folder}' ({exc.strerror}); caching disabled.")
            save_embeddings = False

        prefix = filename.split("/")[-1].split(".")[0]
        # The cache key must include the checkpoint and the pooling mode. With
        # only {dataset}/{backbone}/{split}, a sweep over five models and three
        # pooling modes overwrites one file thirteen times, and any later run
        # with load_embeddings=True would silently read another model's vectors.
        tag = getattr(embedder, "cache_tag", "") or ""
        out_fname = os.path.join(backbone_folder, f"{prefix}{tag}__{pooling}.pickle")
        print(out_fname)

    if load_embeddings:
        if os.path.exists(out_fname):
            print(f"We found the file {out_fname}. It seems that we have computed the embeddings ... \n")
            print("Loading the embeddings from that file")

            with open(out_fname, "rb") as handle:
                embeddings = pickle.load(handle)

            return embeddings
        else:
            raise FileNotFoundError(f"We could not find file {out_fname}")
    else:

        dataset_val = DNADataset(
            file_path=filename,
            embedder=embedder,
            randomize_offset=False,
            max_length=660,
            dataset_format=dataset,
            target=target,
        )

        dl_val_kwargs = {
            "batch_size": batch_size,
            "drop_last": False,
            "sampler": None,
            "shuffle": False,
            "pin_memory": True,
        }

        dataloader_val = torch.utils.data.DataLoader(dataset_val, **dl_val_kwargs)
        embeddings_list = []
        id_list = []
        with torch.no_grad():
            for _batch_idx, (sequences, _id, att_mask) in tqdm(enumerate(dataloader_val)):
                sequences = sequences.view(-1, sequences.shape[-1]).to(device)
                att_mask = att_mask.view(-1, att_mask.shape[-1]).to(device)

                # call each model's wrapper
                if backbone == "NT":
                    out = embedder.model(sequences, output_hidden_states=True, attention_mask=att_mask)[
                        "hidden_states"
                    ][-1]

                elif backbone == "Hyena_DNA":
                    out = embedder.model(sequences)["last_hidden_state"]

                elif backbone in ["DNABERT", "DNABERT-2", "DNABERT-S"]:
                    out = embedder.model(sequences, attention_mask=att_mask)[0]

                elif backbone == "BarcodeBERT":
                    out = embedder.model(sequences, att_mask).hidden_states[-1]

                elif backbone == "ConvNova":
                    # The attention mask is passed through so that the
                    # hybrids' transformer blocks and pooling heads exclude
                    # padding; the plain ConvNova encoder ignores it.
                    out = embedder.model.encode(sequences, att_mask)

                # ============================================================
                # Sequence pooling
                # ============================================================

                # out should be [batch, sequence_length, hidden_size]
                # att_mask should be [batch, sequence_length]

                if pooling in ("auto", "model"):
                    # Use the model's own learned pooling head when it has one.
                    # This matters: for the hybrids the head IS part of the model
                    # and was trained jointly, so mean-pooling their features
                    # would discard the readout that was learned. Models without
                    # a head (plain ConvNova, BarcodeBERT) fall back to mean, so
                    # "auto" reproduces the previous default for them.
                    head = getattr(getattr(embedder, "model", None), "pool", None)
                    if head is not None:
                        out = head(out, att_mask)
                    else:
                        if pooling == "model":
                            raise ValueError(
                                f"--pooling model was requested but backbone "
                                f"{backbone} has no pooling head."
                            )
                        m = att_mask.unsqueeze(-1).bool()
                        out = out.masked_fill(~m, 0.0).sum(dim=1) / att_mask.sum(
                            dim=1
                        ).clamp(min=1).unsqueeze(1)

                elif pooling == "mean":

                    n_embeddings = att_mask.sum(dim=1).clamp(min=1)

                    mask = att_mask.unsqueeze(-1).bool()

                    out = out.masked_fill(~mask, 0.0)

                    out = out.sum(dim=1)

                    out = out / n_embeddings.unsqueeze(1)

                elif pooling == "max":

                    mask = att_mask.unsqueeze(-1).bool()

                    # Ignore padding positions
                    out = out.masked_fill(~mask, float("-inf"))

                    # Pool over SEQUENCE dimension
                    out = out.max(dim=1).values

                elif pooling == "gem":

                    # Fixed smooth-max readout (log-sum-exp, p = 1), available
                    # for any backbone so the mean/max/gem comparison can be run
                    # on models that were trained without a learned head.
                    from barcodebert.pooling import GeMPool

                    if not hasattr(embedder, "_eval_gem"):
                        embedder._eval_gem = GeMPool(
                            out.shape[-1], learnable=False
                        ).to(out.device)
                    out = embedder._eval_gem(out, att_mask)

                else:
                    raise ValueError(
                        f"Unknown pooling method: {pooling}. "
                        f"Choose from ['auto', 'model', 'mean', 'max', 'gem']."
                    )

                # Move embeddings back to CPU and convert to numpy array
                embeddings = out.cpu().numpy()

                # Collect embeddings
                embeddings_list.append(embeddings)
                id_list.append(_id)

        # Concatenate all embeddings into a single numpy array
        all_embeddings = np.vstack(embeddings_list)
        all_ids = np.hstack(np.concatenate([*id_list]))

        to_save_embeddings = {"data": all_embeddings, "ids": all_ids}
        if save_embeddings:
            # Caching is a convenience, not the result: a read-only working
            # directory must not fail a run whose embeddings are already in hand.
            try:
                print(f"Saving embeddings to {out_fname}")
                with open(out_fname, "wb") as handle:
                    pickle.dump(to_save_embeddings, handle, protocol=pickle.HIGHEST_PROTOCOL)
            except OSError as exc:
                print(f"Could not cache embeddings ({exc.strerror}); continuing.")
        else:
            print("save_embeddings flag set to False. skipping pickle saving")
        return to_save_embeddings


def labels_from_df(filename, target_level, label_pipeline):
    df = pd.read_csv(filename, sep="\t" if filename.endswith(".tsv") else ",", keep_default_na=False)
    labels = df[target_level].to_list()
    return np.array(list(map(label_pipeline, labels)))
