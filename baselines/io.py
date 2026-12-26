"""
Input/output utilities.
"""

import os

import pandas as pd
import torch

from baselines.embedders import (
    BarcodeBERTEmbedder,
    DNABert2Embedder,
    DNABertEmbedder,
    DNABertSEmbedder,
    HyenaDNAEmbedder,
    NucleotideTransformerEmbedder,
    ConvNovaEmbedder,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)


def load_baseline_model(backbone_name, *args, **kwargs):

    backbones = {
        "NT": NucleotideTransformerEmbedder,
        "Hyena_DNA": HyenaDNAEmbedder,
        "DNABERT-2": DNABert2Embedder,
        "DNABERT-S": DNABertSEmbedder,
        "BarcodeBERT": BarcodeBERTEmbedder,
        "DNABERT": DNABertEmbedder,
        "ConvNova": ConvNovaEmbedder,
    }

    # Positional arguments as a list
    # Keyword arguments as a dictionary
    checkpoints = {
        "NT": (["InstaDeepAI/nucleotide-transformer-v2-50m-multi-species"], kwargs),
        "Hyena_DNA": (["LongSafari/hyenadna-tiny-1k-seqlen-d256-hf"], kwargs),
        "DNABERT-2": (["zhihan1996/DNABERT-2-117M"], kwargs),
        "DNABERT-S": (["zhihan1996/DNABERT-S"], kwargs),
        "DNABERT": (["pretrained_models/6-new-12w-0"], kwargs),
        "BarcodeBERT": ([], kwargs),
        "ConvNova": ([], kwargs),
    }

    out_dimensions = {
        "NT": 512,
        "Hyena_DNA": 256,
        "DNABERT-2": 768,
        "DNABERT": 768,
        "DNABERT-S": 768,
        "BarcodeBERT": 768,
        "ConvNova": 256,
    }

    positional_args, keyword_args = checkpoints[backbone_name]
    embedder = backbones[backbone_name](*positional_args, **keyword_args)
    # Prefer the width the loaded model actually reports. The table above is a
    # fallback for backbones that do not expose one; a stale hard-coded value
    # silently mis-shapes the pooled embedding for any other width.
    embedder.hidden_size = getattr(embedder, "hidden_size", None) or out_dimensions[backbone_name]
    return embedder


def save_results_csv(results, model, task, output_file="all_results.csv"):
    results = results.copy()
    results["model"] = model
    results["task"] = task

    df = pd.DataFrame([results])

    # Appending to a CSV is a convenience, not the result. On a read-only
    # working directory (a Kaggle /kaggle/input dataset mount, for instance)
    # this used to raise *after* the metrics had already been printed, turning a
    # successful evaluation into a non-zero exit. Fall back to a temp directory
    # and say where it went.
    try:
        write_header = not os.path.exists(output_file)
        df.to_csv(output_file, mode="a", header=write_header, index=False)
    except OSError as exc:
        import tempfile

        fallback = os.path.join(tempfile.gettempdir(), os.path.basename(output_file))
        try:
            write_header = not os.path.exists(fallback)
            df.to_csv(fallback, mode="a", header=write_header, index=False)
            print(f"Could not write '{output_file}' ({exc.strerror}); appended to {fallback}")
        except OSError:
            print(f"Could not write results CSV anywhere ({exc.strerror}); metrics printed above.")


def append_text_result(path, line):
    """Append a line to a results file, tolerating a read-only working directory.

    On a Kaggle ``/kaggle/input`` mount (or any read-only cwd) this used to raise
    *after* the metrics had already been computed and printed, turning a
    successful evaluation into a non-zero exit.
    """
    import tempfile

    try:
        with open(path, "a") as f:
            f.write(line)
        return path
    except OSError as exc:
        fallback = os.path.join(tempfile.gettempdir(), os.path.basename(path))
        try:
            with open(fallback, "a") as f:
                f.write(line)
            print(f"Could not write '{path}' ({exc.strerror}); appended to {fallback}")
            return fallback
        except OSError:
            print(f"Could not write '{path}' ({exc.strerror}); metrics printed above.")
            return None
