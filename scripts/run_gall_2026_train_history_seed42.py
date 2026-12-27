#!/usr/bin/env python3
"""Train Gall1U/Gall2U/Gall3U/Gall4U on the six 2026 rating buckets."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JOBS = [
    ("Gall1U", "gall1_u_2026_train_seed42.json", "GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6"),
    ("Gall2U", "gall2_u_2026_train_seed42.json", "GPU-bed5ea67-3159-105e-446d-28dcb1991ede"),
    ("Gall3U", "gall3_u_2026_train_seed42.json", "GPU-57b7239d-a933-1516-848e-7026465e3c47"),
    ("Gall4U", "gall4_u_2026_train_seed42.json", "GPU-f149884f-4989-3f56-23e2-8932c7d466a8"),
]
GPU_UUIDS = [x[2] for x in JOBS]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_gpus() -> None:
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True).splitlines()
    available = {line.split(",", 1)[0].strip(): line.split(",", 1)[1].strip() for line in rows}
    v100s = {uuid for uuid, name in available.items() if "V100" in name}
    if v100s != set(GPU_UUIDS):
        raise RuntimeError(f"V100 UUID set changed: {sorted(v100s)}")


def verify_data() -> dict[str, object]:
    pack = ROOT / "datasets/experiments/gall_2026_train_seed42_v1"
    manifest_path = pack / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_path = ROOT / manifest["train_file"]["path"]
    if manifest["train_file"]["views"] != 900_000 or train_path.stat().st_size != manifest["train_file"]["bytes"]:
        raise RuntimeError("Unexpected 2026 Gall training pool size")
    if sha256(train_path) != manifest["train_file"]["sha256"]:
        raise RuntimeError("2026 Gall training pool hash mismatch")
    validation_path = ROOT / manifest["validation"]["path"]
    if validation_path.stat().st_size == 0 or sha256(validation_path) != manifest["validation"]["sha256"]:
        raise RuntimeError("October validation pack hash mismatch")
    if manifest.get("duplicate_g_pid_views") != 0 or manifest.get("train_validation_target_game_overlap") != 0:
        raise RuntimeError("Gall 2026 train package has duplicate targets or validation overlap")
    return {"manifest": manifest, "path": str(manifest_path.relative_to(ROOT)), "sha256": sha256(manifest_path)}


def main() -> int:
    verify_gpus()
    data = verify_data()
    jobs = []
    for model_id, config_name, gpu_uuid in JOBS:
        config_path = ROOT / "configs/experiments" / config_name
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config["model_id"] != model_id or config["weight_mode"] != "uniform":
            raise RuntimeError(f"Unexpected Gall 2026 config: {config_path}")
        out_dir = ROOT / config["output_dir"]
        if out_dir.exists():
            raise FileExistsError(f"Refusing to overwrite Gall 2026 run: {out_dir}")
        jobs.append((model_id, config_path, gpu_uuid))

    log_root = ROOT / "logs/gall_2026_train_seed42"
    log_root.mkdir(parents=True, exist_ok=True)
    queue_root = ROOT / "runs/gall_2026_train_seed42"
    queue_root.mkdir(parents=True, exist_ok=True)
    children = []
    for model_id, config_path, gpu_uuid in jobs:
        env = os.environ.copy()
        env.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu_uuid,
            "AR3_GPU_UUID": gpu_uuid, "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        })
        log_path = log_root / f"train_{model_id}_seed42.log"
        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            proc = subprocess.Popen(
                [str(Path(sys.executable)), "-u", "-m", "train.rating_band_ar3",
                 "--config", str(config_path.relative_to(ROOT)), "--device", "cuda:0"],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        (queue_root / f"{model_id}.pid").write_text(f"{proc.pid}\n")
        children.append((model_id, gpu_uuid, log_path, proc))
        print(f"STARTED {model_id} GPU={gpu_uuid} PID={proc.pid} LOG={log_path}", flush=True)

    failures = []
    for model_id, gpu_uuid, log_path, proc in children:
        code = proc.wait()
        print(f"EXIT {model_id} code={code} GPU={gpu_uuid}", flush=True)
        if code:
            failures.append({"model_id": model_id, "gpu_uuid": gpu_uuid, "exit_code": code, "log": str(log_path)})
    record = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model_ids": [x[0] for x in JOBS],
        "gpu_uuids": GPU_UUIDS,
        "weight_mode": "uniform",
        "train_views": data["manifest"]["train_file"]["views"],
        "validation_views": data["manifest"]["validation"]["views"],
        "data_manifest": data["path"],
        "data_manifest_sha256": data["sha256"],
        "data_role_note": "the 2026 rating buckets were explicitly used as training data for these runs; do not reuse them as a held-out test for these models",
        "failures": failures,
    }
    (queue_root / "queue_complete.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
