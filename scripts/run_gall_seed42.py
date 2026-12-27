#!/usr/bin/env python3
"""Launch Gall U/L/E/C on the four approved V100 UUIDs."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODES = [
    ("GallU", "gall_u_seed42.json", "GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6"),
    ("GallL", "gall_l_seed42.json", "GPU-bed5ea67-3159-105e-446d-28dcb1991ede"),
    ("GallE", "gall_e_seed42.json", "GPU-57b7239d-a933-1516-848e-7026465e3c47"),
    ("GallC", "gall_c_seed42.json", "GPU-f149884f-4989-3f56-23e2-8932c7d466a8"),
]
GPU_UUIDS = [item[2] for item in MODES]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_gpus() -> None:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True
    ).splitlines()
    available = {line.split(",", 1)[0].strip(): line.split(",", 1)[1].strip() for line in rows}
    v100s = {uuid for uuid, name in available.items() if "V100" in name}
    if v100s != set(GPU_UUIDS):
        raise RuntimeError(f"V100 UUID set changed: {sorted(v100s)}")


def verify_data() -> dict[str, object]:
    manifest_path = ROOT / "datasets/experiments/gall_seed42_v1/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("validation_start") != "2025-10-01" or manifest.get("validation_end") != "2025-11-01":
        raise RuntimeError("Gall pack does not have the required October 2025 validation window")
    if manifest.get("target_game_overlap") != 0:
        raise RuntimeError("Gall train/validation target game overlap is nonzero")
    if manifest["train"]["views"] != 3_144_015 or manifest["validation"]["views"] != 311_077:
        raise RuntimeError("Gall pack view counts do not match the audited source")
    for name in ("train.bin", "valid.bin"):
        path = ROOT / "datasets/experiments/gall_seed42_v1" / name
        expected = manifest["files"][name]
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise RuntimeError(f"Gall data hash/size mismatch: {path}")
    return {"path": str(manifest_path.relative_to(ROOT)), "sha256": sha256(manifest_path), "manifest": manifest}


def main() -> int:
    verify_gpus()
    data_info = verify_data()
    python = Path(sys.executable)
    jobs = []
    for model_id, config_name, gpu_uuid in MODES:
        config_path = ROOT / "configs/experiments" / config_name
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["model_id"] != model_id:
            raise RuntimeError(f"Config/model ID mismatch: {config_path}")
        out_dir = ROOT / config["output_dir"]
        if out_dir.exists():
            raise FileExistsError(f"Refusing to overwrite Gall run: {out_dir}")
        jobs.append((model_id, config_path, gpu_uuid, out_dir))

    log_root = ROOT / "logs/gall_seed42"
    log_root.mkdir(parents=True, exist_ok=True)
    queue_root = ROOT / "runs/gall_seed42"
    queue_root.mkdir(parents=True, exist_ok=True)
    processes = []
    for model_id, config_path, gpu_uuid, out_dir in jobs:
        env = os.environ.copy()
        env.update(
            {
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "CUDA_VISIBLE_DEVICES": gpu_uuid,
                "AR3_GPU_UUID": gpu_uuid,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            }
        )
        log_path = log_root / f"train_{model_id}_seed42.log"
        log = log_path.open("w", encoding="utf-8", buffering=1)
        command = [str(python), "-u", "-m", "train.rating_band_ar3", "--config", str(config_path.relative_to(ROOT)), "--device", "cuda:0"]
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        log.close()
        (queue_root / f"{model_id}.pid").write_text(f"{process.pid}\n")
        processes.append((model_id, gpu_uuid, log_path, process))
        print(f"STARTED {model_id} GPU={gpu_uuid} PID={process.pid} LOG={log_path}", flush=True)

    failures = []
    for model_id, gpu_uuid, log_path, process in processes:
        code = process.wait()
        print(f"EXIT {model_id} code={code} GPU={gpu_uuid}", flush=True)
        if code:
            failures.append({"model_id": model_id, "gpu_uuid": gpu_uuid, "exit_code": code, "log": str(log_path)})
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "models": [item[0] for item in MODES],
        "gpu_uuids": GPU_UUIDS,
        "data_manifest": data_info["path"],
        "data_manifest_sha256": data_info["sha256"],
        "train_views": data_info["manifest"]["train"]["views"],
        "validation_views": data_info["manifest"]["validation"]["views"],
        "failures": failures,
    }
    (queue_root / "queue_complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
