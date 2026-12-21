#!/usr/bin/env python3
"""Exercise configured OOM backoff on an explicitly selected CUDA device."""
import argparse
import gc

import torch

from train_transformer.T_P_model.model import WDL
from train_transformer.M_N_model.ar3 import AR3WDL
from train_transformer.batch_policy import select_microbatch


def run_tp(device, model_size, history, effective, maximum, minimum):
    model = WDL(model_size, history).to(device)

    def probe(batch):
        x = torch.zeros((batch, 16, 7), device=device, dtype=torch.float32)
        logits = model(x)
        loss = logits.square().mean()
        loss.backward()
        del x, logits, loss

    plan = select_microbatch(model, device, effective, maximum, minimum, probe)
    del model
    torch.cuda.empty_cache()
    return plan


def run_ar3(device, width, ffn, history, effective, maximum, minimum):
    model = AR3WDL(width, 3, 4, ffn, 0.1, history).to(device)

    def probe(batch):
        diff = torch.zeros((batch, history + 1), device=device)
        mean = torch.zeros_like(diff)
        result = torch.zeros((batch, history), device=device, dtype=torch.long)
        logits = model(diff, mean, result)
        loss = logits.square().mean()
        loss.backward()
        del diff, mean, result, logits, loss

    plan = select_microbatch(model, device, effective, maximum, minimum, probe)
    del model
    torch.cuda.empty_cache()
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--effective-batch", type=int, default=1024)
    parser.add_argument("--max-probe-batch", type=int, default=524288)
    parser.add_argument("--min-micro-batch", type=int, default=128)
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("run with CUDA_VISIBLE_DEVICES set to an approved V100 UUID")
    if torch.cuda.device_count() != 1:
        parser.error("expose exactly one approved GPU with CUDA_VISIBLE_DEVICES")
    torch.cuda.set_device(device)
    print("device", torch.cuda.get_device_name(device), flush=True)

    cases = (
        ("T15", run_tp, ("full", 15)),
        ("P15", run_tp, ("pilot_40k", 15)),
        ("M15", run_ar3, (64, 256, 15)),
        ("N15", run_ar3, (32, 128, 15)),
    )
    for model_id, runner, model_args in cases:
        plan = runner(device, *model_args, args.effective_batch,
                      args.max_probe_batch, args.min_micro_batch)
        if plan["microbatch"] * plan["accumulation_steps"] != args.effective_batch:
            raise AssertionError(model_id + ": effective batch changed")
        print(model_id, plan, flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
