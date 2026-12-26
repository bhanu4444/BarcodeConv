# BarcodeConv

Code and reproducibility notebook for:

> **BarcodeConv: Trainable Sequence Pooling for Convolutional DNA Barcode
> Representation Learning on Unseen Taxa**
> Bhanu Pratap Singh, Sangeeta Sharma
> Department of Computer Science and Engineering,
> National Institute of Technology Hamirpur, Himachal Pradesh 177005, India

---

## What this is

Self-supervised DNA barcode encoders are trained with masked language
modelling, which predicts individual nucleotides. Downstream they are used only
through the **pooled sequence embedding** — for nearest-neighbour retrieval of
genera absent from training, and for zero-shot clustering against Barcode Index
Numbers. That embedding never enters the MLM loss, so the pooling operator gets
no gradient.

For a transformer this costs little. For a dilated convolutional encoder, whose
token features describe local windows, it costs a great deal: on one frozen
checkpoint, swapping mean pooling for max pooling moves unseen-genus accuracy by
**18.35 points**.

BarcodeConv closes the gap. A generalised-mean (GeM) pooling head with a
learnable per-channel exponent condenses the token features during
pre-training, and the pooled vector is fed back into nucleotide prediction
through FiLM conditioning, so the reconstruction loss also shapes the embedding.
At inference the GeM head and the FiLM layer are discarded and embeddings are
taken by max pooling. The two added modules cost about 0.13 M parameters.

## Headline results

CANADA-1.5M, frozen encoder, no fine-tuning. kNN = unseen-genus 1-nearest-neighbour
accuracy; AMI = BIN-level zero-shot clustering; HM = their harmonic mean.

| Model | Params (M) | kNN | AMI | HM |
|---|---:|---:|---:|---:|
| BarcodeBERT | 29.1 | 78.50 | 79.90 | 79.19 |
| ConvNova (unmodified) | 13.3 | 77.09 | 84.08 | 80.43 |
| **BarcodeConv** | **13.3** | **82.23** | **86.36** | **84.24** |

Transferred to BIOSCAN-5M with no re-training ($r=0.5$ checkpoint), BarcodeConv
reaches 55.65 kNN / 84.75 AMI against BarcodeBERT's 40.99 / 75.63 — the margin
grows from 4.74 points on CANADA-1.5M to 14.66 points under distribution shift.

## Contents

```
BarcodeConv_reproduce.ipynb   reproduces every table and figure in the paper
barcodebert/                  the model and the pre-training loop
  hybrids.py                    ConvNovaHybrid: encoder + pooling head + FiLM
  pooling.py                    mean / max / GeM / attention / perceiver / pyramid
  masking.py                    i.i.d. and span masking
  objectives.py                 optional VICReg / Barlow Twins sequence losses
  model_factory.py              --arch -> model
  pretraining.py                entry point: python -m barcodebert.pretraining
  third_party/convnova_cnn.py   vendored ConvNova encoder (Bo et al., 2025)
baselines/                    evaluation
  knn_probing.py                nearest-neighbour probing
  zsc.py                        zero-shot clustering
  embedders.py                  one wrapper per backbone
  diagnostics.py                embedding-geometry statistics
data/download_HF_CanInv.py    fetches CANADA-1.5M
requirements.txt              pinned dependencies used for the published runs
CITATION.cff                  how to cite this software
LICENSE                       MIT (LICENSE.BarcodeBERT covers the inherited code)
```

`tests/smoke_test.py` is the self-test the notebook runs in section 2.1; it
asserts, among other things, that the MLM loss really does reach the pooling
head through FiLM, and that it does not when FiLM is switched off.
`scripts/kaggle/` holds the two-GPU launcher and the paired kNN/ZSC runner.

The encoder, training loop and evaluation scripts live in a separate code tree,
so the same commands run unchanged from a terminal, a SLURM script or
`torchrun`. Section 2 of the notebook locates that tree: upload the code zip to
the session and leave `CFG["CODE_ZIP"]` pointing at it, or point `CFG["CODE_URL"]`
at the published repository once it exists.

## Quick start

Open `BarcodeConv_reproduce.ipynb` in Google Colab, Kaggle or Jupyter. Upload the
code zip alongside it, edit the single `CFG` dictionary in §1 — nothing else —
then run top to bottom.

To **check the published numbers** without retraining: run §1–§4, place the
released checkpoints under `<CKPT_ROOT>/CANADA-1.5M/<registry key>/`, then run
§6–§9. A few hours on one GPU.

To **retrain from scratch**: run §5 as well. One configuration is about 10 h on
a single A100; all seven are roughly three GPU-days.

Each reproduction cell prints the value it obtained next to the value published
in the paper, with the difference, so a disagreement is visible immediately.

## Data

Neither corpus is redistributed here.

* **CANADA-1.5M** — downloaded by the notebook from the Hugging Face mirror
  published with BarcodeBERT. 47,086 reference / 4,278 query barcodes.
* **BIOSCAN-5M** — rebuilt from the metadata released at
  <https://github.com/bioscan-ml/BIOSCAN-5M>, split with `data_split.py` from
  BarcodeMAE. 117,991 reference / 3,396 query barcodes. Evaluation only; no
  BIOSCAN-5M sequence enters pre-training.

§3.3 of the notebook asserts these split sizes, so a differently built split
fails loudly rather than silently changing a metric.

## Requirements

Python 3.10+, PyTorch 2.x, and one CUDA GPU. Evaluation needs ≥ 8 GB; the
published pre-training ran on a single A100 40 GB with bf16. On a T4 use
`--amp=fp16` or `--amp=auto` — `torch.cuda.is_bf16_supported()` returns True
there because bf16 is *emulated*, and it runs slower than fp32.

## Known limitations

Stated here as well as in the paper, because they bound what these numbers
support:

* **One seed per configuration.** Every run used seed 42 and was trained once.
  The spread across seeds is unknown, so small differences — between mask
  ratios 0.3 and 0.5, for instance — are not resolvable from this evidence.
* **Baselines are quoted, not re-run.** The genomic foundation models and
  BarcodeBERT come from their original publications. Only ConvNova and
  BarcodeConv are re-run here.
* **Pre-training used CANADA-1.5M only.**
* **One encoder, one depth, two pooling operators.** Attention-based pooling and
  sequence-level contrastive objectives are not compared.

## Fixes to the upstream evaluation code

Carried in the code tree, and worth knowing if you compare against other papers:

* `zsc.py` hard-coded `n_clusters=3479`, one CANADA-1.5M split's species count.
  AMI is sensitive to the cluster count, so this made scores incomparable across
  splits and corpora. It now defaults to the number of distinct labels;
  `--n-clusters` still overrides.
* `knn_probing.py` and `zsc.py` assumed CANADA-1.5M's column layout, so
  `--taxon=bin` read the wrong column on BIOSCAN-5M, where the BIN label is
  `dna_bin` rather than `bin_uri`. On the kNN side the local `target_level` was
  never assigned on that branch. Both are fixed; §3.2 of the notebook applies
  the patch idempotently if you are running against an unpatched tree.
* The eval `--pooling` default is `auto`: the model's own trained head when it
  has one, mean otherwise. `mean` / `max` / `gem` remain forceable, which is how
  the single-checkpoint pooling ablation is run.
* ConvNova is vendored into `barcodebert/third_party/`, so there is no
  `sys.path.append` to an external checkout.
* `torch.load` passes `weights_only=False` for PyTorch ≥ 2.6.
* Writing `all_results.csv` to a read-only working directory no longer aborts a
  run that already printed its metrics.

## Citing

See `CITATION.cff`. Cite the paper for the method and this repository for the
code. A Zenodo archive with a permanent DOI will be minted at the `v1.0.0` tag;
until then cite the commit:

```
BarcodeConv [software]. https://github.com/bhanu4444/BarcodeConv
```

## Licence

MIT, see `LICENSE`. The vendored ConvNova encoder (Bo et al., 2025) and the
evaluation harness derived from BarcodeBERT (Millán Arias et al., 2026) retain
their original licences.
