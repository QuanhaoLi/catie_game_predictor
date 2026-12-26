#!/usr/bin/env python3
"""Evaluate every G checkpoint on every 2026 rating-band test bucket.

Four V100 workers receive a deterministic round-robin assignment. Each worker
runs one evaluation at a time with a single physical GPU exposed as cuda:0.
Completed, hash-matched outputs are reused on restart; partial outputs are
isolated until their predictions and metrics pass validation.
"""

from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = ROOT / "datasets/experiments/casual_2026_all_rating_bands_seed42_v2"
RUN_ROOT = ROOT / "runs/g_series_2026_test_seed42/results"
LOG_ROOT = ROOT / "logs/g_series_2026_test_seed42"
REPORT_ROOT = ROOT / "reports/g_series_2026_test_seed42"
EVALUATOR = ROOT / "train/evaluate_rating_band_ar3.py"

MODEL_ORDER = [
    "G0-500",
    "G500-1000",
    "G1000-1500",
    "G1500-2000",
    "G2000-2500",
    "G2500-3000",
]
MODEL_CHECKPOINTS = {
    "G0-500": "runs/g_series_seed42/G0-500/model.pt",
    "G500-1000": "runs/rating_band_500_1000_seed42/N15U/model.pt",
    "G1000-1500": "runs/g_series_seed42/G1000-1500/model.pt",
    "G1500-2000": "runs/g_series_seed42/G1500-2000/model.pt",
    "G2000-2500": "runs/g_series_seed42/G2000-2500/model.pt",
    "G2500-3000": "runs/g_series_seed42/G2500-3000/model.pt",
}
BAND_ORDER = ["0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000"]
GPU_UUIDS = [
    "GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6",
    "GPU-bed5ea67-3159-105e-446d-28dcb1991ede",
    "GPU-57b7239d-a933-1516-848e-7026465e3c47",
    "GPU-f149884f-4989-3f56-23e2-8932c7d466a8",
]
EXPECTED_VIEWS = 150_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_models() -> dict[str, Path]:
    models: dict[str, Path] = {}
    for model_id in MODEL_ORDER:
        checkpoint = ROOT / MODEL_CHECKPOINTS[model_id]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint for {model_id}: {checkpoint}")
        models[model_id] = checkpoint
    return models


def load_bands() -> dict[str, dict[str, object]]:
    manifest_path = TEST_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "casual_2026_rating_bands_v1":
        raise RuntimeError(f"Unexpected 2026 test manifest schema: {manifest.get('schema')}")
    raw_bands = manifest["rating_buckets"]
    bands: dict[str, dict[str, object]] = {}
    for label in BAND_ORDER:
        entry = raw_bands[label]
        data_path = ROOT / entry["file"]
        if not data_path.is_file():
            raise FileNotFoundError(f"Missing 2026 test bucket {label}: {data_path}")
        actual_hash = sha256(data_path)
        if actual_hash != entry["sha256"]:
            raise RuntimeError(f"Hash mismatch for {label}: {actual_hash} != {entry['sha256']}")
        if entry["bytes"] != 91_800_000 or entry["selected_views"] != EXPECTED_VIEWS:
            raise RuntimeError(f"Unexpected size or view count in 2026 bucket {label}: {entry}")
        bands[label] = {
            "path": data_path,
            "sha256": actual_hash,
            "views": int(entry["selected_views"]),
            "games": int(entry["distinct_games"]),
        }
    return bands


def verify_gpus() -> None:
    rows = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"], text=True
    ).splitlines()
    available = {line.split(",", 1)[0].strip(): line.split(",", 1)[1].strip() for line in rows}
    v100s = {uuid for uuid, name in available.items() if "V100" in name}
    if v100s != set(GPU_UUIDS):
        raise RuntimeError(f"V100 UUID set changed; expected {GPU_UUIDS}, found {sorted(v100s)}")


def validate_existing(out_dir: Path, checkpoint_hash: str, data_hash: str) -> dict[str, object] | None:
    if not out_dir.exists():
        return None
    metrics_path = out_dir / "metrics.json"
    predictions_path = out_dir / "predictions.csv"
    if not metrics_path.is_file() or not predictions_path.is_file():
        raise RuntimeError(f"Incomplete output exists; preserving it and refusing overwrite: {out_dir}")
    result = json.loads(metrics_path.read_text(encoding="utf-8"))
    if result.get("checkpoint_sha256") != checkpoint_hash or result.get("data_sha256") != data_hash:
        raise RuntimeError(f"Existing output provenance differs; refusing overwrite: {out_dir}")
    m = result["metrics"]
    if m.get("views") != EXPECTED_VIEWS or sum(1 for _ in predictions_path.open(encoding="utf-8")) != EXPECTED_VIEWS + 1:
        raise RuntimeError(f"Existing output has an unexpected denominator: {out_dir}")
    return result


def run_one(task: tuple[str, str], gpu_uuid: str, models: dict[str, Path], bands: dict[str, dict[str, object]]) -> dict[str, object]:
    model_id, band = task
    checkpoint = models[model_id]
    data_path = bands[band]["path"]
    checkpoint_hash = sha256(checkpoint)
    data_hash = str(bands[band]["sha256"])
    final_dir = RUN_ROOT / model_id / band.replace("-", "_")
    existing = validate_existing(final_dir, checkpoint_hash, data_hash)
    if existing is not None:
        print(f"SKIP verified {model_id} x {band} on {gpu_uuid}", flush=True)
        return {"model_id": model_id, "rating_band": band, "gpu_uuid": gpu_uuid, "status": "reused", "result": existing}

    partial_root = RUN_ROOT / ".partial"
    partial_root.mkdir(parents=True, exist_ok=True)
    partial_dir = partial_root / f"{model_id}__{band.replace('-', '_')}"
    if partial_dir.exists():
        shutil.rmtree(partial_dir)
    log_path = LOG_ROOT / f"{model_id}__{band.replace('-', '_')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": gpu_uuid,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        }
    )
    command = [
        sys.executable,
        "-m",
        "train.evaluate_rating_band_ar3",
        "--checkpoint",
        str(checkpoint.relative_to(ROOT)),
        "--data",
        str(Path(data_path).relative_to(ROOT)),
        "--out",
        str(partial_dir.relative_to(ROOT)),
        "--device",
        "cuda:0",
    ]
    print(f"START {model_id} x {band} gpu={gpu_uuid}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode:
        raise RuntimeError(f"Evaluation failed for {model_id} x {band}; see {log_path}")
    result = json.loads((partial_dir / "metrics.json").read_text(encoding="utf-8"))
    if result.get("checkpoint_sha256") != checkpoint_hash or result.get("data_sha256") != data_hash:
        raise RuntimeError(f"Evaluator provenance mismatch for {model_id} x {band}; see {log_path}")
    metrics = result["metrics"]
    if metrics.get("views") != EXPECTED_VIEWS or metrics.get("games") != bands[band]["games"]:
        raise RuntimeError(f"Evaluator denominator mismatch for {model_id} x {band}: {metrics}")
    predictions = partial_dir / "predictions.csv"
    if sum(1 for _ in predictions.open(encoding="utf-8")) != EXPECTED_VIEWS + 1:
        raise RuntimeError(f"Prediction row count mismatch for {model_id} x {band}")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(partial_dir, final_dir)
    print(f"DONE {model_id} x {band} LL={metrics['log_loss']:.9f} gpu={gpu_uuid}", flush=True)
    return {"model_id": model_id, "rating_band": band, "gpu_uuid": gpu_uuid, "status": "completed", "result": result}


def write_reports(results: list[dict[str, object]], models: dict[str, Path], bands: dict[str, dict[str, object]]) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    good: list[dict[str, object]] = []
    failed: list[dict[str, object]] = []
    for item in results:
        if "error" in item:
            failed.append(item)
            continue
        result = item["result"]
        metrics = result["metrics"]
        good.append(
            {
                "model_id": item["model_id"],
                "rating_band": item["rating_band"],
                "games": metrics["games"],
                "views": metrics["views"],
                "log_loss": metrics["log_loss"],
                "brier": metrics["brier"],
                "accuracy": metrics["accuracy"],
                "macro_f1": metrics["macro_f1"],
                "draw_recall": metrics["draw_recall"],
                "checkpoint_sha256": result["checkpoint_sha256"],
                "data_sha256": result["data_sha256"],
                "gpu_uuid": item["gpu_uuid"],
                "status": item["status"],
            }
        )
    order = {(model_id, band): i for i, (model_id, band) in enumerate((m, b) for m in MODEL_ORDER for b in BAND_ORDER)}
    good.sort(key=lambda row: order[(str(row["model_id"]), str(row["rating_band"]))])
    fields = [
        "model_id", "rating_band", "games", "views", "log_loss", "brier", "accuracy",
        "macro_f1", "draw_recall", "checkpoint_sha256", "data_sha256", "gpu_uuid", "status",
    ]
    with (REPORT_ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(good)

    lines = [
        "# G-series 2026 rating-band test",
        "",
        "Six G checkpoints were evaluated on each of the six 2026 casual Blitz test buckets.",
        "The 36 pairs use the manifest's full 150,000-view denominator per bucket and game-equal metrics.",
        "",
        "## Log Loss",
        "",
        "| Model | " + " | ".join(BAND_ORDER) + " |",
        "|---|" + "---:|" * len(BAND_ORDER),
    ]
    by_pair = {(str(row["model_id"]), str(row["rating_band"])): row for row in good}
    for model_id in MODEL_ORDER:
        cells = []
        for band in BAND_ORDER:
            row = by_pair.get((model_id, band))
            cells.append(f"{row['log_loss']:.6f}" if row else "—")
        lines.append(f"| {model_id} | " + " | ".join(cells) + " |")
    lines.extend(["", "Full Log Loss, Brier, Accuracy, Macro F1, Draw Recall, game counts, hashes and GPU UUIDs are in `summary.csv`.", ""])
    if failed:
        lines.extend(["## Failed pairs", ""])
        lines.extend(f"- {item['model_id']} × {item['rating_band']}: {item['error']}" for item in failed)
    else:
        lines.append("All 36 model × bucket evaluations completed and passed hash and denominator checks.")
    (REPORT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "test_manifest": str((TEST_ROOT / "manifest.json").relative_to(ROOT)),
        "test_manifest_sha256": sha256(TEST_ROOT / "manifest.json"),
        "models": {key: {"checkpoint": str(value.relative_to(ROOT)), "sha256": sha256(value)} for key, value in models.items()},
        "test_buckets": {key: {"path": str(value["path"].relative_to(ROOT)), "sha256": value["sha256"], "views": value["views"], "games": value["games"]} for key, value in bands.items()},
        "expected_pairs": len(MODEL_ORDER) * len(BAND_ORDER),
        "completed_pairs": len(good),
        "failed_pairs": failed,
        "gpu_uuids": GPU_UUIDS,
    }
    (REPORT_ROOT / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    verify_gpus()
    models = load_models()
    bands = load_bands()
    tasks = [(model_id, band) for model_id in MODEL_ORDER for band in BAND_ORDER]
    workers: list[list[tuple[str, str]]] = [[] for _ in GPU_UUIDS]
    for index, task in enumerate(tasks):
        workers[index % len(GPU_UUIDS)].append(task)
    print(f"Validated {len(models)} checkpoints, {len(bands)} buckets, {len(tasks)} pairs, and four V100 UUIDs.", flush=True)
    results: list[dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(GPU_UUIDS)) as pool:
        future_to_gpu = {
            pool.submit(_run_worker, gpu, worker_tasks, models, bands): gpu
            for gpu, worker_tasks in zip(GPU_UUIDS, workers)
        }
        for future in concurrent.futures.as_completed(future_to_gpu):
            results.extend(future.result())
    write_reports(results, models, bands)
    failures = [item for item in results if "error" in item]
    print(f"Finished {len(results) - len(failures)}/{len(tasks)} pairs; report: {REPORT_ROOT}", flush=True)
    return 1 if failures else 0


def _run_worker(gpu_uuid: str, tasks: list[tuple[str, str]], models: dict[str, Path], bands: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    completed: list[dict[str, object]] = []
    for task in tasks:
        try:
            completed.append(run_one(task, gpu_uuid, models, bands))
        except Exception as exc:  # Keep the remaining round-robin queue moving.
            model_id, band = task
            message = f"{type(exc).__name__}: {exc}"
            print(f"FAILED {model_id} x {band} gpu={gpu_uuid}: {message}", flush=True)
            completed.append({"model_id": model_id, "rating_band": band, "gpu_uuid": gpu_uuid, "status": "failed", "error": message})
    return completed


if __name__ == "__main__":
    raise SystemExit(main())
