"""How fast can the two GPUs exchange data? (all-gather and reduce-scatter, like FSDP does)

NCCL_DEBUG=INFO torchrun --nproc_per_node 2 scripts/nccl_bench.py 2>&1 | grep -E "via|GB/s"
"""

import os
import time

import torch
import torch.distributed as dist

rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
dev = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
torch.cuda.set_device(dev)
dist.init_process_group("nccl", device_id=dev)

for mb in (64, 256):
    n = mb * 2**20 // 2  # bf16 elements per GPU shard
    shard = torch.randn(n, device=dev, dtype=torch.bfloat16)
    full = torch.empty(n * world, device=dev, dtype=torch.bfloat16)
    for name, fn in (
        ("all_gather", lambda: dist.all_gather_into_tensor(full, shard)),
        ("reduce_scatter", lambda: dist.reduce_scatter_tensor(shard, full)),
    ):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(10):
            fn()
        torch.cuda.synchronize()
        gbs = mb * world / 1024 * 10 / (time.perf_counter() - t)
        if rank == 0:
            print(f"{name:15s} {mb * world:5d} MB: {gbs:6.1f} GB/s", flush=True)
dist.destroy_process_group()
