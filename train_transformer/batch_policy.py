"""CUDA microbatch probing with OOM backoff and preserved effective batches."""
import gc

import torch


def probe_candidates(maximum, minimum):
    candidate=int(maximum);minimum=int(minimum)
    if candidate<1 or minimum<1 or candidate<minimum:
        raise ValueError("invalid OOM probe range")
    while candidate>=minimum:
        yield candidate
        candidate//=2


def select_microbatch(model, device, effective_batch, max_probe_batch=262144,
                      min_microbatch=64, probe=None):
    """Probe from the configured ceiling downward; accumulate to the fixed batch.

    ``probe(batch)`` must run one training-shaped forward/backward pass without
    stepping the optimizer. The model is left with cleared gradients.
    """
    effective_batch = int(effective_batch)
    min_microbatch = int(min_microbatch)
    if effective_batch < 1 or min_microbatch < 1:
        raise ValueError("batch sizes must be positive")
    device = torch.device(device)
    if device.type != "cuda":
        return {"microbatch": effective_batch, "accumulation_steps": 1,
                "largest_safe_probe": effective_batch, "oom_retries": 0}
    if probe is None:
        raise ValueError("CUDA OOM probing requires a probe callback")

    safe = None
    oom_retries = 0
    for candidate in probe_candidates(max(effective_batch,int(max_probe_batch)),min_microbatch):
        try:
            model.zero_grad(set_to_none=True)
            probe(candidate)
            torch.cuda.synchronize(device)
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            safe = candidate
            break
        except Exception as exc:
            model.zero_grad(set_to_none=True)
            message=str(exc).lower()
            capacity_failure=(isinstance(exc,torch.cuda.OutOfMemoryError) or "out of memory" in message
                or "invalid configuration argument" in message or "launch out of resources" in message)
            if not capacity_failure:
                raise
            oom_retries += 1
            del exc
            gc.collect()
            torch.cuda.empty_cache()
    if safe is None:
        raise torch.cuda.OutOfMemoryError(
            f"No safe microbatch at or above {min_microbatch} for effective batch {effective_batch}")

    microbatch = min(effective_batch, safe)
    while effective_batch % microbatch:
        microbatch //= 2
    if microbatch < min_microbatch:
        raise torch.cuda.OutOfMemoryError("safe microbatch cannot divide the effective batch")
    return {"microbatch": microbatch,
            "accumulation_steps": effective_batch // microbatch,
            "largest_safe_probe": safe,
            "oom_retries": oom_retries}
