import json
import os
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> dict:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
    }


def get_checkpoint_size_mb(checkpoint_path: str) -> float:
    size_bytes = os.path.getsize(checkpoint_path)
    return round(size_bytes / (1024 * 1024), 3)


def measure_batch_latency(
    forward_fn,
    sample_batch,
    batch_size: int,
    warmup_iters: int = 20,
    timed_iters: int = 200,
    device: str = "cuda",
) -> dict:
    """
    forward_fn(sample_batch) runs a single forward pass in inference mode.
    Returns mean latency per batch (ms), per-sample latency (ms), and throughput (tweets/sec).
    """
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    # Apple-silicon GPUs ("mps") also run work in the background, so we must
    # wait for them too before reading the clock. (Peak memory is only
    # recorded on CUDA; PyTorch has no peak-memory counter for MPS.)
    use_mps = device.startswith("mps") and torch.backends.mps.is_available()

    def wait_for_gpu():
        if use_cuda:
            torch.cuda.synchronize()
        elif use_mps:
            torch.mps.synchronize()

    with torch.inference_mode():
        # Warm-up phase
        for _ in range(warmup_iters):
            _ = forward_fn(sample_batch)
        wait_for_gpu()
        if use_cuda:
            torch.cuda.reset_peak_memory_stats()

        # Timed phase
        latencies_ms = []
        for _ in range(timed_iters):
            wait_for_gpu()
            start = time.perf_counter()

            _ = forward_fn(sample_batch)

            wait_for_gpu()
            end = time.perf_counter()
            latencies_ms.append((end - start) * 1000.0)

    lat_arr = np.array(latencies_ms)
    mean_batch_ms = float(np.mean(lat_arr))
    std_batch_ms = float(np.std(lat_arr))
    mean_per_tweet_ms = mean_batch_ms / batch_size
    throughput_tweets_per_sec = float((batch_size * 1000.0) / mean_batch_ms)

    peak_vram_mb = None
    if use_cuda:
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    return {
        f"batch_{batch_size}_mean_ms": round(mean_batch_ms, 4),
        f"batch_{batch_size}_std_ms": round(std_batch_ms, 4),
        f"batch_{batch_size}_per_tweet_ms": round(mean_per_tweet_ms, 4),
        f"batch_{batch_size}_tweets_per_sec": round(throughput_tweets_per_sec, 2),
        f"batch_{batch_size}_peak_vram_mb": peak_vram_mb,
    }


def run_benchmark(
    model_name: str,
    model: nn.Module,
    checkpoint_path: str,
    make_batch_fn,
    output_dir: str,
    device: str = "cuda",
) -> dict:
    """
    make_batch_fn(batch_size) -> model input for that batch size.
    """
    model.eval()
    model.to(device)

    stats = {"model_name": model_name, "device": device}
    stats.update(count_parameters(model))
    stats["checkpoint_size_mb"] = get_checkpoint_size_mb(checkpoint_path)

    def forward_fn(batch):
        if isinstance(batch, dict):
            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in batch.items()}
            return model(**batch)
        if hasattr(batch, "to"):
            batch = batch.to(device)
        return model(batch)

    for bs in [1, 32]:
        sample = make_batch_fn(bs)
        stats.update(measure_batch_latency(forward_fn, sample, batch_size=bs, device=device))

    out_path = Path(output_dir) / model_name
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "benchmark.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    return stats