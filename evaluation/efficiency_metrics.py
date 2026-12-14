"""Measure the actual inference callable, without algebraic NFE extrapolation."""
from contextlib import nullcontext
import time

import numpy as np
import torch


def count_parameters(modules):
    unique = {id(p): p for module in modules if module is not None for p in module.parameters()}
    return dict(parameters_total=sum(p.numel() for p in unique.values()),
                parameters_trainable=sum(p.numel() for p in unique.values() if p.requires_grad))


def precision_context(device, precision):
    if precision == 'fp32':
        return nullcontext()
    if precision not in ('bf16', 'fp16'):
        raise ValueError('precision must be fp32, bf16, or fp16')
    return torch.autocast(device_type=device.type,
                          dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)


def measure_flops(infer):
    """Report registered FLOPs only; explicitly inventory uncounted operations."""
    try:
        # CPU operator events include the shapes of CUDA-dispatched operations.
        # The same profiler works under inference_mode in both PyTorch 2.1 and 2.11.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    record_shapes=True, with_flops=True) as profiler:
            output = infer()
            del output
        events = profiler.key_averages()
        counted = {event.key: int(event.flops) for event in events if event.flops}
        uncounted = {event.key: int(event.count) for event in events if not event.flops}
        return dict(flops_measured=sum(counted.values()), flops_estimated=None,
                    flops_method='torch.profiler.profile(with_flops=True, record_shapes=True)',
                    flops_status='partial_registered_operations_only',
                    flops_convention='multiply and add = 2 FLOPs; not MACs',
                    flops_by_operator=counted,
                    flops_uncounted_operations=dict(sorted(uncounted.items())),
                    flops_limitations='Profiler formulas primarily cover matrix products, '
                    '2D convolution and selected elementwise operations. Zero-FLOP events '
                    'are inventoried; some are containers with counted child events. '
                    'Random, resize, argmax, attention and custom kernels may be uncounted. '
                    'This is a partial count, not complete end-to-end FLOPs.')
    except Exception as exc:
        return dict(flops_measured=None, flops_estimated=None, flops_status='unavailable',
                    flops_method='torch.profiler.profile(with_flops=True, record_shapes=True)',
                    flops_error=f'{type(exc).__name__}: {exc}')


def benchmark_efficiency(infer, modules, device, precision='fp32', warmup=20, repetitions=100):
    device = torch.device(device)
    if warmup < 0 or repetitions <= 0:
        raise ValueError('warmup must be >= 0 and repetitions > 0')
    for module in modules:
        if module is not None:
            module.eval()
    result = count_parameters(modules)
    result.update(pytorch_version=torch.__version__, cuda_version=torch.version.cuda,
                  precision=precision, device=str(device), batch_size=1,
                  warmup=warmup, repetitions=repetitions,
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  cudnn_benchmark=torch.backends.cudnn.benchmark,
                  cudnn_deterministic=torch.backends.cudnn.deterministic,
                  matmul_precision=torch.get_float32_matmul_precision(),
                  matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                  cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices), torch.inference_mode(), precision_context(device, precision):
        result.update(measure_flops(infer))
        if device.type != 'cuda':
            result.update(gpu=None, latency_status='unavailable: CUDA required',
                          memory_status='unavailable: CUDA required',
                          latency_mean_ms=None, latency_median_ms=None,
                          latency_std_ms=None, latency_p95_ms=None,
                          gpu_allocated_before_mib=None, gpu_peak_allocated_mib=None,
                          gpu_additional_peak_mib=None)
            return result
        result['gpu'] = torch.cuda.get_device_name(device)
        for _ in range(warmup):
            output = infer()
            del output
        torch.cuda.synchronize(device)
        times = []
        for _ in range(repetitions):
            torch.cuda.synchronize(device)
            start = time.perf_counter()
            output = infer()
            torch.cuda.synchronize(device)
            times.append((time.perf_counter() - start) * 1000)
            del output
        # A separate forward measures memory, after warmup and before any metric work.
        torch.cuda.synchronize(device)
        before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        output = infer()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        result.update(latency_mean_ms=float(np.mean(times)), latency_median_ms=float(np.median(times)),
                      latency_std_ms=float(np.std(times)), latency_p95_ms=float(np.percentile(times, 95)),
                      latency_status='measured: synchronized wall time, input already on device',
                      gpu_allocated_before_mib=before / 2**20, gpu_peak_allocated_mib=peak / 2**20,
                      gpu_additional_peak_mib=(peak-before) / 2**20,
                      gpu_peak_reserved_mib=torch.cuda.max_memory_reserved(device) / 2**20,
                      memory_status='one inference after warmup; model and input resident; output included')
        del output
    return result
