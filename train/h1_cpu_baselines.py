"""Fit CPU Logistic Regression and CatBoost on the full Gall H1 feature set."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from data_processing.pack import readbin
from train.h1_feature_ablation import metrics, sha256, write_predictions


ROOT = Path(__file__).resolve().parents[1]
BANDS = ("0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000")


def h1_features(rows: np.ndarray) -> np.ndarray:
    x = rows["x"]
    return np.concatenate((x[:, 15, 0:2], x[:, 14, 0:2], x[:, 14, 2:5]), axis=1).astype(np.float32)


def _score(model, features: np.ndarray, rows: np.ndarray) -> dict[str, object]:
    probabilities = np.asarray(model.predict_proba(features), dtype=np.float64)
    classes = np.asarray(model.classes_, dtype=np.int64)
    if not np.array_equal(classes, np.asarray([0, 1, 2])):
        aligned = np.zeros((len(features), 3), dtype=np.float64)
        for index, label in enumerate(classes):
            aligned[:, label] = probabilities[:, index]
        probabilities = aligned
    return {"metrics": metrics(rows, probabilities), "probabilities": probabilities}


def _save_split(model_id: str, model, features: np.ndarray, rows: np.ndarray,
                output: Path, split: str, band: str | None = None) -> dict[str, object]:
    suffix = split if band is None else f"{split}_{band.replace('-', '_')}"
    output_path = output / "predictions" / model_id / suffix
    if output_path.exists():
        metric_path = output_path / "metrics.json"
        prediction_path = output_path / "predictions.csv"
        if not metric_path.is_file() or not prediction_path.is_file():
            raise RuntimeError(f"incomplete existing baseline output: {output_path}")
        prior = json.loads(metric_path.read_text(encoding="utf-8"))
        if prior.get("model_id") != model_id or prior["metrics"].get("views") != len(rows):
            raise RuntimeError(f"baseline output provenance mismatch: {output_path}")
        return prior
    scored = _score(model, features, rows)
    output_path.mkdir(parents=True, exist_ok=False)
    write_predictions(output_path / "predictions.csv", rows, scored["probabilities"])
    result = {"model_id": model_id, "split": split, "rating_band": band,
              "metrics": scored["metrics"]}
    (output_path / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run(config_path: Path) -> dict[str, object]:
    config_path = config_path if config_path.is_absolute() else ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    train_path, valid_path = ROOT / config["train"], ROOT / config["validation"]
    output = ROOT / config["output_dir"]
    if (output / "run.json").is_file():
        prior = json.loads((output / "run.json").read_text(encoding="utf-8"))
        if prior.get("config_sha256") == sha256(config_path):
            return prior
        raise ValueError("existing CPU baseline run uses a different config")
    train, valid = readbin(train_path), readbin(valid_path)
    if len(train) != 3_144_015 or len(valid) != 311_077:
        raise ValueError(f"Gall source sizes changed: {len(train)} / {len(valid)}")
    if np.intersect1d(np.unique(train["g"]), np.unique(valid["g"])).size:
        raise ValueError("train/October validation target games overlap")
    x_train, y_train = h1_features(train), train["y"].astype(np.int64)
    x_valid, y_valid = h1_features(valid), valid["y"].astype(np.int64)
    output.mkdir(parents=True, exist_ok=True)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_valid_scaled = scaler.transform(x_valid)
    logistic = LogisticRegression(solver="lbfgs", C=1.0, max_iter=200,
                                  random_state=int(config["seed"]))
    logistic_path = output / "logistic_regression.joblib"
    logistic_reused = logistic_path.exists()
    logistic_seconds = None
    if logistic_reused:
        saved = joblib.load(logistic_path)
        scaler, logistic = saved["scaler"], saved["model"]
        x_valid_scaled = scaler.transform(x_valid)
    else:
        start = time.monotonic()
        logistic.fit(x_train_scaled, y_train)
        joblib.dump({"scaler": scaler, "model": logistic}, logistic_path)
        logistic_seconds = time.monotonic() - start

    cat_cfg = config["catboost"]
    _, valid_inverse, valid_counts = np.unique(valid["g"], return_inverse=True, return_counts=True)
    valid_pool = Pool(x_valid, y_valid, weight=(1.0 / valid_counts[valid_inverse]).astype(np.float64))
    catboost = CatBoostClassifier(loss_function="MultiClass", eval_metric="MultiClass",
        iterations=int(cat_cfg["iterations"]), depth=int(cat_cfg["depth"]),
        learning_rate=float(cat_cfg["learning_rate"]), l2_leaf_reg=float(cat_cfg["l2_leaf_reg"]),
        random_seed=int(config["seed"]), thread_count=int(cat_cfg["thread_count"]),
        allow_writing_files=True, train_dir=str(output / "catboost_info"),
        save_snapshot=True, snapshot_file="h1_catboost_snapshot.bkp",
        snapshot_interval=60, verbose=100)
    cat_start = time.monotonic()
    catboost_path = output / "catboost.cbm"
    catboost_reused = catboost_path.exists()
    cat_seconds = None
    if catboost_reused:
        catboost.load_model(str(catboost_path))
    else:
        catboost.fit(x_train, y_train, eval_set=valid_pool,
            early_stopping_rounds=int(cat_cfg["early_stopping_rounds"]), use_best_model=True)
        catboost.save_model(str(catboost_path))
        cat_seconds = time.monotonic() - cat_start

    records = []
    for model_id, model, scaled in (
        ("H1-LogisticRegression", logistic, True), ("H1-CatBoost", catboost, False)):
        transform = (lambda x: scaler.transform(x)) if scaled else (lambda x: x)
        records.append(_save_split(model_id, model, transform(x_valid), valid, output, "validation"))
        test_root = ROOT / config["test_root"]
        manifest = json.loads((test_root / "manifest.json").read_text(encoding="utf-8"))
        for band in BANDS:
            entry = manifest["rating_buckets"][band]
            path = ROOT / entry["file"]
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"2026 bucket hash mismatch: {band}")
            rows = readbin(path)
            if len(rows) != int(entry["selected_views"]):
                raise ValueError(f"2026 bucket row count mismatch: {band}")
            records.append(_save_split(model_id, model, transform(h1_features(rows)), rows,
                                       output, "2026", band))

    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ("model_id", "split", "rating_band", "games", "views", "log_loss",
                  "brier", "accuracy", "macro_f1", "draw_recall")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in records:
            metric = row["metrics"]
            writer.writerow({"model_id": row["model_id"], "split": row["split"],
                "rating_band": row["rating_band"], "games": metric["games"],
                "views": metric["views"], "log_loss": metric["log_loss"],
                "brier": metric["brier"], "accuracy": metric["accuracy"],
                "macro_f1": metric["macro_f1"], "draw_recall": metric["draw_recall"]})
    result = {"config_sha256": sha256(config_path), "train_sha256": sha256(train_path),
        "validation_sha256": sha256(valid_path), "train_views": len(train), "validation_views": len(valid),
        "features": config["features"], "logistic_seconds": logistic_seconds,
        "logistic_iterations": int(np.max(logistic.n_iter_)),
        "logistic_model_reused": logistic_reused,
        "catboost_seconds": cat_seconds, "catboost_best_iteration": int(catboost.get_best_iteration()),
        "catboost_model_reused": catboost_reused,
        "results": records}
    (output / "run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
        default=Path("configs/experiments/h1_cpu_baselines_seed42.json"))
    args = parser.parse_args()
    print(json.dumps(run(args.config), indent=2), flush=True)


if __name__ == "__main__":
    main()
