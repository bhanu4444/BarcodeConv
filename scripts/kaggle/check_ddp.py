#!/usr/bin/env python
"""
30-second sanity check for multi-GPU training on this machine.

    torchrun --standalone --nproc_per_node=2 scripts/kaggle/check_ddp.py

Run this BEFORE a long pretraining job. It exercises exactly the collectives
pretraining uses (broadcast, all_reduce, a DDP step with GradScaler/fp16) with
the same NCCL defaults, and prints what precision the GPU really supports.
If this hangs, pretraining would hang too -- see the printed hints.
"""

import os
import sys
import time

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from barcodebert import utils  # noqa: E402


def main():
    if "LOCAL_RANK" not in os.environ:
        print("Launch me with torchrun, e.g.  torchrun --standalone --nproc_per_node=2 scripts/kaggle/check_ddp.py")
        sys.exit(2)
    rank, local_rank, world = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local_rank)
        utils.apply_nccl_workarounds()
    utils.init_distributed(use_cuda=use_cuda, local_rank=local_rank, timeout_minutes=2)
    dev = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    if rank == 0:
        print(f"torch {torch.__version__} | world size {world} | backend {dist.get_backend()}")
        for k in ("NCCL_P2P_DISABLE", "NCCL_IB_DISABLE", "NCCL_P2P_LEVEL", "CUDA_VISIBLE_DEVICES"):
            print(f"  {k}={os.environ.get(k, '<unset>')}")
        if use_cuda:
            for i in range(torch.cuda.device_count()):
                cap = torch.cuda.get_device_capability(i)
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}  capability {cap}  "
                      f"{torch.cuda.get_device_properties(i).total_memory / 2**30:.1f} GiB")
            print(f"  native bf16: {utils.native_bf16_supported()}  -> use --amp "
                  f"{'bf16' if utils.native_bf16_supported() else 'fp16'} (or --amp auto)")
        sys.stdout.flush()

    t0 = time.time()
    x = torch.full((4,), float(rank + 1), device=dev)
    dist.all_reduce(x)
    expected = world * (world + 1) / 2
    ok_ar = bool(torch.allclose(x, torch.full_like(x, expected)))

    obj = [f"hello from rank {rank}"]
    dist.broadcast_object_list(obj, src=0)

    model = torch.nn.Sequential(torch.nn.Conv1d(5, 64, 9, padding=4), torch.nn.GELU(), torch.nn.Conv1d(64, 5, 1)).to(dev)
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank] if use_cuda else None)
    opt = torch.optim.AdamW(ddp.parameters(), lr=1e-3)
    amp = torch.float16 if use_cuda else None
    scaler = torch.amp.GradScaler("cuda" if use_cuda else "cpu", enabled=amp is not None)
    for _ in range(3):
        inp = torch.randn(8, 5, 660, device=dev)
        with torch.autocast(dev.type, dtype=amp or torch.float32, enabled=amp is not None):
            loss = ddp(inp).float().pow(2).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
    w = next(model.parameters()).detach().flatten()[:16].clone()
    gathered = [torch.zeros_like(w) for _ in range(world)]
    dist.all_gather(gathered, w)
    ok_sync = all(torch.allclose(g, gathered[0]) for g in gathered)

    if rank == 0:
        print(f"all_reduce ok: {ok_ar} | broadcast ok: {obj[0]!r} | DDP weights identical on all ranks: {ok_sync} "
              f"| {time.time() - t0:.1f}s")
        print("PASS -- multi-GPU training should work." if ok_ar and ok_sync else "FAIL -- see above.")
    utils.barrier(use_cuda, local_rank)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
