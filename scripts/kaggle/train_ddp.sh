#!/usr/bin/env bash
# Multi-GPU pretraining launcher (Kaggle "GPU T4 x2", or any single node).
#
#   bash scripts/kaggle/train_ddp.sh  <any barcodebert.pretraining flags>
#
# - Uses every visible GPU (override: NGPU=1 bash scripts/kaggle/train_ddp.sh ...).
# - --batch-size is PER GPU. Global batch = --batch-size x NGPU, and the learning
#   rate is scaled from the global batch automatically (lr x global/64).
# - Sets the NCCL defaults Kaggle's two T4s need (peer-to-peer off); anything you
#   export beforehand wins.
# - Adds --amp auto unless you pass --amp yourself (fp16 on T4, bf16 on A100/L4).
#
# Resuming: re-run the SAME command with the same --checkpoint, --epochs and
# global batch. It picks up after the last finished epoch, on any GPU count.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ -z "${NGPU:-}" ]]; then
  NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
fi
if [[ "$NGPU" -lt 1 ]]; then
  echo "No GPU visible. For a CPU smoke test use: NGPU=2 ... --no-cuda" >&2
  NGPU=1
fi

# Kaggle T4 x2: NCCL's P2P transport hangs at the first all-reduce. Use SHM.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
# One intra-op thread per rank; the DataLoader workers do the CPU work.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# Surface the real error instead of a silent hang if a collective ever stalls.
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export PYTHONUNBUFFERED=1

EXTRA=()
HAS_AMP=0
for a in "$@"; do [[ "$a" == --amp || "$a" == --amp=* ]] && HAS_AMP=1; done
[[ $HAS_AMP -eq 0 ]] && EXTRA+=("--amp=auto")

echo "Launching on $NGPU process(es) from $REPO_ROOT"
set -x
exec torchrun --standalone --nproc_per_node="$NGPU" -m barcodebert.pretraining "$@" "${EXTRA[@]}"
