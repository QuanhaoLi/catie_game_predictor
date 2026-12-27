#!/usr/bin/env python3
"""Evaluate every Gall checkpoint on all six 2026 rating-band test buckets."""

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
MODELS = {
    "GallU": "runs/gall_seed42/GallU/model.pt",
    "Gall1U": "runs/gall_history_seed42/Gall1U/model.pt",
    "Gall2U": "runs/gall_history_seed42/Gall2U/model.pt",
    "Gall3U": "runs/gall_history_seed42/Gall3U/model.pt",
    "Gall4U": "runs/gall_history_seed42/Gall4U/model.pt",
    "Gall10U": "runs/gall_history_seed42/Gall10U/model.pt",
    "Gall5U": "runs/gall_history_seed42/Gall5U/model.pt",
    "Gall0U": "runs/gall_history_seed42/Gall0U/model.pt",
    "GallL": "runs/gall_seed42/GallL/model.pt",
    "GallE": "runs/gall_seed42/GallE/model.pt",
    "GallC": "runs/gall_seed42/GallC/model.pt",
}
BANDS = ["0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000"]
GPU_UUIDS = [
    "GPU-4b84b2a8-f7ca-a4ed-85a8-94eb2d198eb6",
    "GPU-bed5ea67-3159-105e-446d-28dcb1991ede",
    "GPU-57b7239d-a933-1516-848e-7026465e3c47",
    "GPU-f149884f-4989-3f56-23e2-8932c7d466a8",
]
TEST_ROOT = ROOT / "datasets/experiments/casual_2026_all_rating_bands_seed42_v2"
RUN_ROOT = ROOT / "runs/gall_2026_test_seed42/results"
LOG_ROOT = ROOT / "logs/gall_2026_test_seed42"
REPORT_ROOT = ROOT / "reports/gall_2026_test_seed42"
EXPECTED_VIEWS = 150_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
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


def load_inputs() -> tuple[dict[str, Path], dict[str, dict[str, object]], dict[str, str]]:
    models = {model_id: ROOT / checkpoint for model_id, checkpoint in MODELS.items()}
    for model_id, checkpoint in models.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Missing checkpoint {model_id}: {checkpoint}")
    manifest_path = TEST_ROOT / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "casual_2026_rating_bands_v1":
        raise RuntimeError("Unexpected 2026 test manifest schema")
    bands: dict[str, dict[str, object]] = {}
    for band in BANDS:
        entry = manifest["rating_buckets"][band]
        data_path = ROOT / entry["file"]
        if not data_path.is_file():
            raise FileNotFoundError(f"Missing 2026 test bucket {band}: {data_path}")
        actual = sha256(data_path)
        if actual != entry["sha256"] or entry["bytes"] != 91_800_000 or entry["selected_views"] != EXPECTED_VIEWS:
            raise RuntimeError(f"Test bucket hash/size/count mismatch: {band}")
        bands[band] = {
            "path": data_path,
            "sha256": actual,
            "views": int(entry["selected_views"]),
            "games": int(entry["distinct_games"]),
        }
    return models, bands, {"path": str(manifest_path.relative_to(ROOT)), "sha256": sha256(manifest_path)}


def existing_result(out_dir: Path, checkpoint_hash: str, data_hash: str) -> dict[str, object] | None:
    if not out_dir.exists():
        return None
    metrics_path = out_dir / "metrics.json"
    predictions_path = out_dir / "predictions.csv"
    if not metrics_path.is_file() or not predictions_path.is_file():
        raise RuntimeError(f"Incomplete result directory; refusing overwrite: {out_dir}")
    result = json.loads(metrics_path.read_text(encoding="utf-8"))
    if result.get("checkpoint_sha256") != checkpoint_hash or result.get("data_sha256") != data_hash:
        raise RuntimeError(f"Existing result provenance mismatch: {out_dir}")
    if result["metrics"].get("views") != EXPECTED_VIEWS:
        raise RuntimeError(f"Unexpected view count in existing result: {out_dir}")
    with predictions_path.open(encoding="utf-8") as stream:
        count = sum(1 for _ in stream) - 1
    if count != EXPECTED_VIEWS:
        raise RuntimeError(f"Prediction row count mismatch: {out_dir}")
    return result


def evaluate_one(model_id: str, band: str, gpu_uuid: str,
                 models: dict[str, Path], bands: dict[str, dict[str, object]]) -> dict[str, object]:
    checkpoint = models[model_id]
    data_path = bands[band]["path"]
    checkpoint_hash = sha256(checkpoint)
    data_hash = str(bands[band]["sha256"])
    final_dir = RUN_ROOT / model_id / band.replace("-", "_")
    previous = existing_result(final_dir, checkpoint_hash, data_hash)
    if previous is not None:
        print(f"SKIP verified {model_id} x {band} GPU={gpu_uuid}", flush=True)
        return {"model_id": model_id, "rating_band": band, "gpu_uuid": gpu_uuid, "status": "reused", "result": previous}

    partial_root = RUN_ROOT / ".partial"
    partial_root.mkdir(parents=True, exist_ok=True)
    partial = partial_root / f"{model_id}__{band.replace('-', '_')}"
    if partial.exists():
        shutil.rmtree(partial)
    log_path = LOG_ROOT / f"{model_id}__{band.replace('-', '_')}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    command = [
        sys.executable, "-m", "train.evaluate_rating_band_ar3",
        "--checkpoint", str(checkpoint.relative_to(ROOT)),
        "--data", str(Path(data_path).relative_to(ROOT)),
        "--out", str(partial.relative_to(ROOT)),
        "--device", "cuda:0",
    ]
    print(f"START {model_id} x {band} GPU={gpu_uuid}", flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode:
        raise RuntimeError(f"Evaluation failed; see {log_path}")
    result = json.loads((partial / "metrics.json").read_text(encoding="utf-8"))
    m = result["metrics"]
    if result.get("checkpoint_sha256") != checkpoint_hash or result.get("data_sha256") != data_hash:
        raise RuntimeError(f"Evaluation provenance mismatch for {model_id} x {band}")
    if m.get("views") != EXPECTED_VIEWS or m.get("games") != bands[band]["games"]:
        raise RuntimeError(f"Evaluation denominator mismatch for {model_id} x {band}: {m}")
    with (partial / "predictions.csv").open(encoding="utf-8") as stream:
        if sum(1 for _ in stream) - 1 != EXPECTED_VIEWS:
            raise RuntimeError(f"Prediction row count mismatch for {model_id} x {band}")
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    os.replace(partial, final_dir)
    print(f"DONE {model_id} x {band} LL={m['log_loss']:.9f} GPU={gpu_uuid}", flush=True)
    return {"model_id": model_id, "rating_band": band, "gpu_uuid": gpu_uuid, "status": "completed", "result": result}


def worker(gpu_uuid: str, tasks: list[tuple[str, str]], models: dict[str, Path],
           bands: dict[str, dict[str, object]]) -> list[dict[str, object]]:
    outputs = []
    for model_id, band in tasks:
        try:
            outputs.append(evaluate_one(model_id, band, gpu_uuid, models, bands))
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            print(f"FAILED {model_id} x {band} GPU={gpu_uuid}: {message}", flush=True)
            outputs.append({"model_id": model_id, "rating_band": band, "gpu_uuid": gpu_uuid, "status": "failed", "error": message})
    return outputs


def write_report(outputs: list[dict[str, object]], models: dict[str, Path],
                 bands: dict[str, dict[str, object]], manifest_info: dict[str, str]) -> None:
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    failures = []
    for item in outputs:
        if "error" in item:
            failures.append(item)
            continue
        result = item["result"]
        m = result["metrics"]
        rows.append({
            "model_id": item["model_id"], "rating_band": item["rating_band"],
            "games": m["games"], "views": m["views"], "log_loss": m["log_loss"],
            "brier": m["brier"], "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
            "draw_recall": m["draw_recall"], "checkpoint_sha256": result["checkpoint_sha256"],
            "data_sha256": result["data_sha256"], "gpu_uuid": item["gpu_uuid"], "status": item["status"],
        })
    order = {(model, band): i for i, (model, band) in enumerate((m, b) for m in MODELS for b in BANDS)}
    rows.sort(key=lambda x: order[(x["model_id"], x["rating_band"])])
    fields = ["model_id", "rating_band", "games", "views", "log_loss", "brier", "accuracy", "macro_f1", "draw_recall", "checkpoint_sha256", "data_sha256", "gpu_uuid", "status"]
    with (REPORT_ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Gall 2026 cross-band inference",
        "",
        f"{len(MODELS)} Gall checkpoints were each evaluated on all six 2026 casual Blitz rating-band test buckets.",
        f"All {len(MODELS) * len(BANDS)} pairs use the manifest's complete 150,000-view denominator and game-equal metrics.",
        "This is an exploratory comparison on the same 2026 snapshot previously used by the G-series matrix.",
        "",
        "## Log Loss",
        "",
        "| Model | " + " | ".join(BANDS) + " |",
        "|---|" + "---:|" * len(BANDS),
    ]
    by_pair = {(r["model_id"], r["rating_band"]): r for r in rows}
    for model in MODELS:
        vals = [f"{by_pair[(model, band)]['log_loss']:.6f}" if (model, band) in by_pair else "—" for band in BANDS]
        lines.append("| " + model + " | " + " | ".join(vals) + " |")
    lines += ["", "Full Brier, Accuracy, Macro F1, Draw Recall, games, views, hashes, and GPU UUIDs are in `summary.csv`.", ""]
    if failures:
        lines += ["## Failed pairs", ""]
        lines += [f"- {x['model_id']} × {x['rating_band']}: {x['error']}" for x in failures]
    else:
        lines.append(f"All {len(MODELS) * len(BANDS)} pairs completed and passed hash and denominator checks.")
    (REPORT_ROOT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    run = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "models": {k: {"checkpoint": str(v.relative_to(ROOT)), "sha256": sha256(v)} for k, v in models.items()},
        "test_manifest": manifest_info["path"], "test_manifest_sha256": manifest_info["sha256"],
        "test_buckets": {k: {"path": str(v["path"].relative_to(ROOT)), "sha256": v["sha256"], "views": v["views"], "games": v["games"]} for k, v in bands.items()},
        "expected_pairs": len(MODELS) * len(BANDS), "completed_pairs": len(rows), "failed_pairs": failures,
        "gpu_uuids": GPU_UUIDS,
    }
    (REPORT_ROOT / "run.json").write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    verify_gpus()
    models, bands, manifest_info = load_inputs()
    tasks = [(model, band) for model in MODELS for band in BANDS]
    assignments = [[] for _ in GPU_UUIDS]
    for i, task in enumerate(tasks):
        assignments[i % len(GPU_UUIDS)].append(task)
    print(f"Validated {len(models)} Gall checkpoints, {len(bands)} test buckets, {len(tasks)} pairs, and four V100 UUIDs.", flush=True)
    outputs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu, jobs, models, bands) for gpu, jobs in zip(GPU_UUIDS, assignments)]
        for future in concurrent.futures.as_completed(futures):
            outputs.extend(future.result())
    write_report(outputs, models, bands, manifest_info)
    failed = sum("error" in x for x in outputs)
    print(f"Finished {len(outputs)-failed}/{len(MODELS) * len(BANDS)} Gall pairs; report: {REPORT_ROOT}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
