#!/usr/bin/env python3
"""Launch the four H1 feature/lag runs, one per approved V100."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
JOBS = [
    ("H1-ResultOnly", "h1_result_only_seed42.json", "GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6"),
    ("H1-RatingOnly", "h1_rating_only_seed42.json", "GPU-bed5ea67-3159-105e-446d-28dcb1991ede"),
    ("H1-Lag2", "h1_lag2_seed42.json", "GPU-57b7239d-a933-1516-848e-7026465e3c47"),
    ("H1-Lag5", "h1_lag5_seed42.json", "GPU-f149884f-4989-3f56-23e2-8932c7d466a8"),
]
GPU_UUIDS = {row[2] for row in JOBS}
OUT = ROOT / "runs/h1_feature_ablation_seed42"
LOG = ROOT / "logs/h1_feature_ablation_seed42"


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def verify_idle_v100s() -> None:
    lines = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,name,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits"], text=True).splitlines()
    found = {}
    for line in lines:
        uuid, name, util, memory = [item.strip() for item in line.split(",")]
        if "Tesla V100-PCIE-16GB" in name:
            found[uuid] = (int(util), int(memory))
    if set(found) != GPU_UUIDS:
        raise RuntimeError(f"V100 UUID inventory changed: {sorted(found)}")
    busy = {uuid: value for uuid, value in found.items() if value[0] > 0 or value[1] > 128}
    if busy:
        raise RuntimeError(f"V100s are not idle: {busy}")
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True)
    if processes.strip() and "No running processes found" not in processes:
        raise RuntimeError(f"existing GPU compute processes: {processes.strip()}")


def run_training() -> int:
    verify_idle_v100s()
    OUT.mkdir(parents=True, exist_ok=True)
    LOG.mkdir(parents=True, exist_ok=True)
    jobs = []
    for model_id, config_name, gpu_uuid in JOBS:
        config_path = ROOT / "configs/experiments" / config_name
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["model_id"] != model_id:
            raise ValueError(f"model/config mismatch: {config_path}")
        env = os.environ.copy()
        env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu_uuid,
            "AR3_GPU_UUID": gpu_uuid, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
        log_path = LOG / f"{model_id}.log"
        stream = log_path.open("a", encoding="utf-8", buffering=1)
        process = subprocess.Popen([
            sys.executable, "-u", "-m", "train.h1_feature_ablation", "fit",
            "--config", str(config_path.relative_to(ROOT)), "--device", "cuda:0"],
            cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True)
        stream.close()
        jobs.append((model_id, gpu_uuid, log_path, process))
        print(f"STARTED {model_id} GPU={gpu_uuid} PID={process.pid} LOG={log_path}", flush=True)

    result = []
    for model_id, gpu_uuid, log_path, process in jobs:
        status = process.wait()
        result.append({"model_id": model_id, "gpu_uuid": gpu_uuid,
                       "log": str(log_path.relative_to(ROOT)), "exit_code": status})
        print(f"EXIT {model_id} code={status}", flush=True)
    record = {"created_utc": now(), "stage": "train", "models": result,
              "completed": sum(row["exit_code"] == 0 for row in result),
              "failed": sum(row["exit_code"] != 0 for row in result)}
    (OUT / "training_queue.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    return 1 if record["failed"] else 0


def main() -> int:
    return run_training()


if __name__ == "__main__":
    raise SystemExit(main())
