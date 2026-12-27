#!/usr/bin/env python3
"""Evaluate each H1 variant on the six fixed 2026 casual rating buckets."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("H1-ResultOnly", "H1-RatingOnly", "H1-Lag2", "H1-Lag5")
BANDS = ("0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000")
GPU_UUIDS = (
    "GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6",
    "GPU-bed5ea67-3159-105e-446d-28dcb1991ede",
    "GPU-57b7239d-a933-1516-848e-7026465e3c47",
    "GPU-f149884f-4989-3f56-23e2-8932c7d466a8",
)
DATA_ROOT = ROOT / "datasets/experiments/casual_2026_all_rating_bands_seed42_v2"
RUN_ROOT = ROOT / "runs/h1_feature_ablation_seed42/results"
LOG_ROOT = ROOT / "logs/h1_feature_ablation_seed42/evaluation"
REPORT_ROOT = ROOT / "reports/h1_feature_ablation_seed42"
EXPECTED_VIEWS = 150_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_idle_v100s() -> None:
    lines = subprocess.check_output([
        "nvidia-smi", "--query-gpu=uuid,name,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits"], text=True).splitlines()
    found = {}
    for line in lines:
        uuid, name, util, memory = [item.strip() for item in line.split(",")]
        if "Tesla V100-PCIE-16GB" in name:
            found[uuid] = (int(util), int(memory))
    if set(found) != set(GPU_UUIDS):
        raise RuntimeError(f"V100 UUID inventory changed: {sorted(found)}")
    busy = {uuid: value for uuid, value in found.items() if value[0] > 0 or value[1] > 128}
    if busy:
        raise RuntimeError(f"V100s are not idle: {busy}")
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True)
    if processes.strip() and "No running processes found" not in processes:
        raise RuntimeError(f"existing GPU compute processes: {processes.strip()}")


def load_inputs() -> tuple[dict[str, Path], dict[str, dict[str, object]], str]:
    manifest_path = DATA_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "casual_2026_rating_bands_v1":
        raise ValueError("unexpected 2026 bucket manifest")
    data = {}
    for band in BANDS:
        entry = manifest["rating_buckets"][band]
        path = ROOT / entry["file"]
        digest = sha256(path)
        if (digest != entry["sha256"] or entry["selected_views"] != EXPECTED_VIEWS
                or path.stat().st_size != entry["bytes"]):
            raise ValueError(f"bucket hash/count/size mismatch: {band}")
        data[band] = {"path": path, "sha256": digest, "games": int(entry["distinct_games"])}
    return {model: ROOT / f"runs/h1_feature_ablation_seed42/{model}/model.pt" for model in MODELS}, data, sha256(manifest_path)


def evaluate_one(model_id: str, band: str, gpu_uuid: str,
                 models: dict[str, Path], bands: dict[str, dict[str, object]]) -> dict[str, object]:
    checkpoint = models[model_id]
    data_path = Path(bands[band]["path"])
    final = RUN_ROOT / model_id / band.replace("-", "_")
    checkpoint_hash = sha256(checkpoint)
    data_hash = str(bands[band]["sha256"])
    metric_path = final / "metrics.json"
    prediction_path = final / "predictions.csv"
    if final.exists():
        if not metric_path.is_file() or not prediction_path.is_file():
            raise RuntimeError(f"incomplete existing evaluation; refusing overwrite: {final}")
        previous = json.loads(metric_path.read_text(encoding="utf-8"))
        if previous.get("checkpoint_sha256") != checkpoint_hash or previous.get("data_sha256") != data_hash:
            raise RuntimeError(f"existing evaluation provenance mismatch: {final}")
        if previous["metrics"].get("views") != EXPECTED_VIEWS:
            raise RuntimeError(f"existing evaluation denominator mismatch: {final}")
        return {"model_id": model_id, "band": band, "gpu_uuid": gpu_uuid,
                "status": "reused", "result": previous}
    final.parent.mkdir(parents=True, exist_ok=True)
    log_path = LOG_ROOT / f"{model_id}__{band.replace('-', '_')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": gpu_uuid,
                "AR3_GPU_UUID": gpu_uuid, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    command = [sys.executable, "-u", "-m", "train.h1_feature_ablation", "evaluate",
        "--checkpoint", str(checkpoint.relative_to(ROOT)), "--data", str(data_path.relative_to(ROOT)),
        "--out", str(final.relative_to(ROOT)), "--device", "cuda:0"]
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"inference failed; see {log_path}")
    result = json.loads(metric_path.read_text(encoding="utf-8"))
    if result["metrics"]["views"] != EXPECTED_VIEWS or result["metrics"]["games"] != bands[band]["games"]:
        raise RuntimeError(f"evaluation denominator mismatch: {model_id} x {band}")
    with prediction_path.open(encoding="utf-8") as stream:
        if sum(1 for _ in stream) - 1 != EXPECTED_VIEWS:
            raise RuntimeError(f"prediction row count mismatch: {model_id} x {band}")
    return {"model_id": model_id, "band": band, "gpu_uuid": gpu_uuid,
            "status": "completed", "result": result}


def worker(gpu_uuid: str, jobs: list[tuple[str, str]], models, bands):
    results = []
    for model_id, band in jobs:
        try:
            row = evaluate_one(model_id, band, gpu_uuid, models, bands)
            print(f"{row['status'].upper()} {model_id} x {band} GPU={gpu_uuid}", flush=True)
            results.append(row)
        except Exception as exc:
            results.append({"model_id": model_id, "band": band, "gpu_uuid": gpu_uuid,
                            "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {model_id} x {band}: {exc}", flush=True)
    return results


def main() -> int:
    verify_idle_v100s()
    models, bands, manifest_hash = load_inputs()
    missing = [str(path) for path in models.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing trained models: " + ", ".join(missing))
    jobs = [(model, band) for model in MODELS for band in BANDS]
    queues = [[] for _ in GPU_UUIDS]
    for index, job in enumerate(jobs):
        queues[index % len(queues)].append(job)
    results = []
    with ThreadPoolExecutor(max_workers=len(GPU_UUIDS)) as pool:
        futures = [pool.submit(worker, gpu, queue, models, bands)
                   for gpu, queue in zip(GPU_UUIDS, queues)]
        for future in as_completed(futures):
            results.extend(future.result())
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    failures = [row for row in results if row["status"] == "failed"]
    fields = ("model_id", "rating_band", "views", "games", "log_loss", "brier",
              "accuracy", "macro_f1", "draw_recall", "gpu_uuid", "checkpoint_sha256", "data_sha256")
    with (REPORT_ROOT / "metrics_2026.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in sorted(results, key=lambda x: (x["model_id"], BANDS.index(x["band"]))):
            if row["status"] == "failed":
                writer.writerow({"model_id": row["model_id"], "rating_band": row["band"],
                                 "gpu_uuid": row["gpu_uuid"]})
                continue
            result = row["result"]
            metric = result["metrics"]
            writer.writerow({
                "model_id": row["model_id"], "rating_band": row["band"],
                "views": metric["views"], "games": metric["games"],
                "log_loss": metric["log_loss"], "brier": metric["brier"],
                "accuracy": metric["accuracy"], "macro_f1": metric["macro_f1"],
                "draw_recall": metric["draw_recall"], "gpu_uuid": row["gpu_uuid"],
                "checkpoint_sha256": result["checkpoint_sha256"],
                "data_sha256": result["data_sha256"],
            })
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "expected_pairs": len(jobs), "completed_pairs": len(results) - len(failures),
        "failed_pairs": failures, "models": list(MODELS), "bands": list(BANDS),
        "data_manifest_sha256": manifest_hash,
        "results": [{"model_id": r["model_id"], "band": r["band"], "gpu_uuid": r["gpu_uuid"],
                     "status": r["status"]} for r in results]}
    (REPORT_ROOT / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
