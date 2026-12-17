"""Hardware detection, Kaggle T4/P100/CPU profiling, and PyTorch DDP lifecycle helpers."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Dict, List

import torch
import torch.distributed as dist


@dataclass
class DistContext:
    world_size: int
    rank: int
    local_rank: int
    device: torch.device
    is_main: bool
    use_amp: bool
    amp_dtype: torch.dtype
    backend: str


def detect_hardware() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_ok else 0
    gpus: List[Dict[str, Any]] = []
    bf16_supported = False
    if cuda_ok:
        bf16_supported = bool(getattr(torch.cuda, "is_bf16_supported", lambda: False)())
        for idx in range(gpu_count):
            props = torch.cuda.get_device_properties(idx)
            gpus.append(
                {
                    "index": idx,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024 ** 3), 2),
                    "compute_capability": f"{props.major}.{props.minor}",
                }
            )
    # P100 (sm_60) supports fp16 compute slowly or without Tensor Cores; T4 (sm_75) has fast fp16 Tensor Cores.
    amp_recommended = False
    if cuda_ok and gpus:
        cc_major = int(gpus[0]["compute_capability"].split(".")[0])
        amp_recommended = cc_major >= 7
    return {
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count() or 1,
        "cuda_available": cuda_ok,
        "gpu_count": gpu_count,
        "gpus": gpus,
        "bf16_supported": bf16_supported,
        "amp_fp16_recommended": amp_recommended,
        "ddp_available": gpu_count >= 2,
    }


def setup_distributed(force_cpu: bool = False, amp: bool = True) -> DistContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if force_cpu or not torch.cuda.is_available():
        device = torch.device("cpu")
        backend = "gloo"
    else:
        n_gpus = torch.cuda.device_count()
        gpu_id = local_rank % max(1, n_gpus)
        device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(device)
        backend = "nccl" if os.name != "nt" else "gloo"

    if world_size > 1 and not dist.is_initialized():
        init_kwargs: Dict[str, Any] = {"backend": backend, "timeout": timedelta(hours=3)}
        if backend == "nccl" and device.type == "cuda":
            try:
                dist.init_process_group(**init_kwargs, device_id=device)
            except TypeError:
                dist.init_process_group(**init_kwargs)
        else:
            dist.init_process_group(**init_kwargs)

    # Automatically avoid slow/unstable FP16 on Pascal (P100 sm_60) unless user overrides, enable on Turing+ (T4/A100).
    use_amp = False
    amp_dtype = torch.float32
    if amp and device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        if props.major >= 8 and getattr(torch.cuda, "is_bf16_supported", lambda: False)():
            use_amp = True
            amp_dtype = torch.bfloat16
        elif props.major >= 7:
            use_amp = True
            amp_dtype = torch.float16
        else:
            # P100 (sm_60): FP32 is numerically cleaner and nearly as fast on P100
            use_amp = False
            amp_dtype = torch.float32

    return DistContext(
        world_size=world_size,
        rank=rank,
        local_rank=local_rank,
        device=device,
        is_main=(rank == 0),
        use_amp=use_amp,
        amp_dtype=amp_dtype,
        backend=backend,
    )


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def gpu_memory_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    return 0.0
