"""
Hardware & Computational Efficiency Profiler for PyTorch Models.
Measures:
1. FLOPs / MACs via PyTorch native FlopCounterMode (zero external dependencies).
2. Peak GPU Memory (VRAM) consumption in MB.
3. Inference Latency (ms/sample) and Throughput (samples/sec) with warm-up.
4. Parameter footprint (trainable vs total).
"""
import gc
import time
from typing import Dict, Any, Tuple
import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode


def format_flops(flops: int) -> str:
    """Formats raw FLOPs integer into human-readable string."""
    if flops >= 1e9:
        return f"{flops / 1e9:.2f} GFLOPs"
    elif flops >= 1e6:
        return f"{flops / 1e6:.2f} MFLOPs"
    elif flops >= 1e3:
        return f"{flops / 1e3:.2f} KFLOPs"
    return f"{flops} FLOPs"


def profile_model_efficiency(
    model: nn.Module,
    sample_input: torch.Tensor,
    device: torch.device,
    warmup_runs: int = 20,
    timed_runs: int = 100
) -> Dict[str, Any]:
    """
    Conducts empirical hardware efficiency profiling.
    Args:
        model: PyTorch model (nn.Module)
        sample_input: Input tensor matching inference batch shape (e.g. (1, 7, 24) or (1, 3, 224, 224))
        device: torch.device (CUDA or CPU)
    Returns:
        Dict containing parameter counts, FLOPs, latency, throughput, and peak VRAM.
    """
    model = model.to("cpu").eval()
    sample_input = sample_input.to("cpu")

    # 1. Parameter counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 2. FLOPs counting via PyTorch native FlopCounterMode
    # Temporarily disable MHA fastpath so nn.TransformerEncoder layers are traced accurately
    prev_mha_fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.no_grad():
            with FlopCounterMode(display=False) as flop_counter:
                model(sample_input)
            total_flops = int(flop_counter.get_total_flops())
    except Exception:
        total_flops = 0
    finally:
        torch.backends.mha.set_fastpath_enabled(prev_mha_fastpath)

    # 3. Total Peak VRAM (Model Weights + Inference Activations) & Latency
    baseline_alloc = 0
    if device.type == "cuda":
        # Trigger lazy CUDA/cuBLAS workspace init before setting baseline
        _ = torch.zeros((1, 1), device=device) @ torch.zeros((1, 1), device=device)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        baseline_alloc = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)

    model = model.to(device)
    sample_input = sample_input.to(device)

    # Warm-up phase
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(sample_input)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

    # Timed inference phase
    latencies = []
    with torch.no_grad():
        for _ in range(timed_runs):
            t_start = time.perf_counter()
            _ = model(sample_input)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t_end = time.perf_counter()
            latencies.append((t_end - t_start) * 1000.0)  # Convert to milliseconds

    avg_latency_ms = float(sum(latencies) / len(latencies))
    batch_size = sample_input.size(0)
    latency_per_sample_ms = avg_latency_ms / max(batch_size, 1)
    throughput_fps = (1000.0 / latency_per_sample_ms) if latency_per_sample_ms > 0 else 0.0

    peak_vram_mb = 0.0
    if device.type == "cuda":
        net_peak_bytes = max(0, torch.cuda.max_memory_allocated(device) - baseline_alloc)
        peak_vram_mb = round(net_peak_bytes / (1024 * 1024), 2)

    return {
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "total_flops": total_flops,
        "flops_formatted": format_flops(total_flops),
        "inference_latency_ms": round(latency_per_sample_ms, 3),
        "throughput_fps": round(throughput_fps, 1),
        "peak_vram_mb": peak_vram_mb,
        "device_used": str(device),
        "input_tensor_shape": list(sample_input.shape),
    }
