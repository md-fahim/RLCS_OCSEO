"""Time veRL's FSDP2 full-state load for the reference model, with and without CPU offload.

Run under torchrun on 2 GPUs. Diagnostic only: prints wall seconds per variant.
"""

import os
import sys
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from transformers import AutoConfig, AutoModelForCausalLM

from verl.utils.fsdp_utils import apply_fsdp2, fsdp2_load_full_state_dict, get_shard_placement_fn


def build(path, rank):
    cfg = AutoConfig.from_pretrained(path)
    if rank == 0:
        return AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2")


def run(path, offload, mesh, rank):
    model = build(path, rank)
    full = model.state_dict()
    pol = CPUOffloadPolicy(pin_memory=True) if offload else None
    kw = {
        "mesh": mesh,
        "mp_policy": MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=True),
        "offload_policy": pol,
        "reshard_after_forward": True,
        "shard_placement_fn": get_shard_placement_fn(fsdp_size=mesh.shape[-1]),
    }
    apply_fsdp2(model, kw, {})
    dist.barrier()
    t = time.time()
    fsdp2_load_full_state_dict(model, full, mesh, pol)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(f"offload={offload} load_seconds={time.time() - t:.1f} peak_gib={torch.cuda.max_memory_allocated() / 2**30:.1f}", flush=True)
    del model, full
    torch.cuda.empty_cache()


def main():
    path = sys.argv[1]
    variants = [v == "1" for v in sys.argv[2].split(",")]
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("fsdp",))
    if rank == 0:
        print(f"torch threads={torch.get_num_threads()} OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}", flush=True)
    for off in variants:
        run(path, off, mesh, rank)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
