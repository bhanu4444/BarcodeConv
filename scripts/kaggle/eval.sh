#!/usr/bin/env bash
# kNN probe + zero-shot clustering for one checkpoint, one GPU each, in parallel.
#
#   bash scripts/kaggle/eval.sh DATASET DATA_DIR CHECKPOINT [POOLING] [KNN_TAXON] [ZSC_TAXON]
#
#   DATASET     CANADA-1.5M | BIOSCAN-5M
#   POOLING     auto (default: the model's own trained head) | mean | max | gem
#   KNN_TAXON   genus (default) | species | bin
#   ZSC_TAXON   bin_uri (default; resolved to dna_bin on BIOSCAN-5M) | species | genus
#
# Evaluation is single-process inference, so the two GPUs are used by running the
# two protocols side by side rather than by DDP. Logs go next to the checkpoint.
set -euo pipefail

if [[ $# -lt 3 ]]; then
  sed -n 2,12p "$0"; exit 2
fi
DATASET="$1"; DATA_DIR="$2"; CKPT="$3"
POOLING="${4:-auto}"; KNN_TAXON="${5:-genus}"; ZSC_TAXON="${6:-bin_uri}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1

OUT="$(dirname "$CKPT")"
if [[ ! -w "$OUT" ]]; then OUT="/kaggle/working/eval_logs"; mkdir -p "$OUT"; fi
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
GPU_ZSC=$(( NGPU > 1 ? 1 : 0 ))

KNN_LOG="$OUT/knn_${KNN_TAXON}_${POOLING}.log"
ZSC_LOG="$OUT/zsc_${ZSC_TAXON}_${POOLING}.log"

run_knn() {
  CUDA_VISIBLE_DEVICES=0 python baselines/knn_probing.py \
    --dataset="$DATASET" --data-dir="$DATA_DIR" --backbone=ConvNova \
    --pretrained_checkpoint="$CKPT" --taxon="$KNN_TAXON" --n-neighbors=1 \
    --metric=cosine --pooling="$POOLING" --disable-wandb > "$KNN_LOG" 2>&1
}
run_zsc() {
  CUDA_VISIBLE_DEVICES=$GPU_ZSC python baselines/zsc.py \
    --dataset="$DATASET" --data-dir="$DATA_DIR" --backbone=ConvNova \
    --pretrained_checkpoint="$CKPT" --taxon="$ZSC_TAXON" --n-neighbors=5 \
    --metric=cosine --pooling="$POOLING" --disable-wandb > "$ZSC_LOG" 2>&1
}

echo "kNN -> GPU 0 (log $KNN_LOG)"
echo "ZSC -> GPU $GPU_ZSC (log $ZSC_LOG)"
RC=0
if [[ "$NGPU" -gt 1 ]]; then
  run_knn & PID_KNN=$!
  run_zsc & PID_ZSC=$!
  wait $PID_KNN || { echo "kNN failed"; RC=1; }
  wait $PID_ZSC || { echo "ZSC failed"; RC=1; }
else
  run_knn || { echo "kNN failed"; RC=1; }
  run_zsc || { echo "ZSC failed"; RC=1; }
fi

echo; echo "=== kNN ($KNN_TAXON, pooling=$POOLING)"
grep -E "accuracy|effective_rank|intra_inter" "$KNN_LOG" | head -8 || tail -20 "$KNN_LOG"
echo; echo "=== ZSC ($ZSC_TAXON, pooling=$POOLING)"
grep -E "AMI|ARI|effective_rank" "$ZSC_LOG" | head -6 || tail -20 "$ZSC_LOG"
exit $RC
