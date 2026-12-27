#!/usr/bin/env python3
"""Decompose WDL log loss and group H1 predictions by opponent reuse/time gap."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data_processing.pack import readbin


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "Gall1U", "H1-ResultOnly", "H1-RatingOnly", "H1-Lag2", "H1-Lag5",
    "H1-LogisticRegression", "H1-CatBoost",
)
BANDS = ("0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000")
TEST_ROOT = ROOT / "datasets/experiments/casual_2026_all_rating_bands_seed42_v2"
OUT = ROOT / "reports/h1_feature_ablation_seed42"
GAP_BINS = (
    (0, 3600, "under_1h"), (3600, 6 * 3600, "1_to_6h"),
    (6 * 3600, 24 * 3600, "6_to_24h"), (24 * 3600, 7 * 86400, "1_to_7d"),
    (7 * 86400, 30 * 86400, "7_to_30d"), (30 * 86400, None, "30d_plus"),
)


def prediction_path(model_id: str, split: str, band: str | None) -> Path:
    if split == "validation":
        if model_id == "Gall1U":
            return ROOT / "runs/gall_history_seed42/Gall1U/validation_predictions.csv"
        if model_id in ("H1-LogisticRegression", "H1-CatBoost"):
            return ROOT / f"runs/h1_feature_ablation_seed42/baselines/predictions/{model_id}/validation/predictions.csv"
        return ROOT / f"runs/h1_feature_ablation_seed42/{model_id}/validation_predictions.csv"
    if band is None:
        raise ValueError("2026 prediction path needs a rating band")
    safe = band.replace("-", "_")
    if model_id == "Gall1U":
        return ROOT / f"runs/gall_2026_test_seed42/results/Gall1U/{safe}/predictions.csv"
    if model_id in ("H1-LogisticRegression", "H1-CatBoost"):
        return ROOT / f"runs/h1_feature_ablation_seed42/baselines/predictions/{model_id}/2026_{safe}/predictions.csv"
    return ROOT / f"runs/h1_feature_ablation_seed42/results/{model_id}/{safe}/predictions.csv"


def load_predictions(path: Path, rows: np.ndarray) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(f"missing predictions: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        required = {"g", "side", "t", "y", "pW", "pD", "pL"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"prediction columns missing from {path}")
        entries = list(reader)
    if len(entries) != len(rows):
        raise ValueError(f"prediction row count mismatch: {path} has {len(entries)} for {len(rows)}")
    key_columns = ("g", "side", "t", "y")
    expected = (rows["g"], rows["side"], rows["t"], rows["y"])
    for col, values in zip(key_columns, expected):
        observed = np.asarray([int(row[col]) for row in entries], dtype=np.int64)
        if not np.array_equal(observed, values.astype(np.int64)):
            raise ValueError(f"prediction key/label mismatch in {path}: {col}")
    probabilities = np.asarray([[float(row[k]) for k in ("pW", "pD", "pL")] for row in entries])
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or (probabilities > 1).any():
        raise ValueError(f"invalid probability in {path}")
    if np.max(np.abs(probabilities.sum(axis=1) - 1.0)) > 1e-6:
        raise ValueError(f"probabilities do not sum to one in {path}")
    return probabilities


def summarize(rows: np.ndarray, probability: np.ndarray,
              mask: np.ndarray | None = None) -> dict[str, float | int]:
    if mask is None:
        mask = np.ones(len(rows), dtype=bool)
    indices = np.flatnonzero(mask)
    if not len(indices):
        return {"games": 0, "views": 0}
    data = rows[indices]
    p = probability[indices]
    y = data["y"].astype(np.int64)
    _, inverse, counts = np.unique(data["g"], return_inverse=True, return_counts=True)
    weight = 1.0 / counts[inverse]
    games = len(counts)
    draw_p = np.clip(p[:, 1], 1e-15, 1 - 1e-15)
    draw_true = y == 1
    draw_loss = -np.log(np.where(draw_true, draw_p, 1 - draw_p))
    decisive = ~draw_true
    conditional_win = np.clip(p[:, 0] / np.maximum(p[:, 0] + p[:, 2], 1e-15), 1e-15, 1 - 1e-15)
    winner_loss = np.zeros(len(y), dtype=np.float64)
    winner_loss[y == 0] = -np.log(conditional_win[y == 0])
    winner_loss[y == 2] = -np.log(1 - conditional_win[y == 2])
    total_loss = -np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1.0))
    draw_brier = np.square(p[:, 1] - draw_true.astype(np.float64))
    agg = lambda v: float(np.bincount(inverse, weights=v * weight).mean())
    result = {
        "games": int(games), "views": int(len(indices)),
        "log_loss": agg(total_loss), "draw_component": agg(draw_loss),
        "winner_component": agg(winner_loss), "draw_brier": agg(draw_brier),
        "draw_loss_on_draws": agg(draw_loss * draw_true),
        "draw_loss_on_decisives": agg(draw_loss * decisive),
        "draw_rate": agg(draw_true.astype(np.float64)),
        "mean_predicted_draw": agg(p[:, 1]),
    }
    if abs(result["log_loss"] - result["draw_component"] - result["winner_component"]) > 1e-9:
        raise AssertionError("decomposed log loss does not sum to the multiclass loss")
    return result


def load_owner_metadata(db_path: Path, all_rows: list[np.ndarray]) -> dict[int, tuple[list[int], int]]:
    game_ids = set()
    for rows in all_rows:
        game_ids.update(map(int, rows["g"]))
        game_ids.update(map(int, rows["hist"][:, -1]))
    game_ids.discard(0)
    uri = f"file:{db_path.resolve()}?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    try:
        cols = {row[1] for row in db.execute("PRAGMA table_info(games)")}
        owner_cols = {row[1] for row in db.execute("PRAGMA table_info(owners)")}
        if not {"g", "finish"}.issubset(cols) or not {"g", "pid"}.issubset(owner_cols):
            raise ValueError("metadata DB needs games(g,finish) and owners(g,pid)")
        db.execute("CREATE TEMP TABLE wanted_games(g INTEGER PRIMARY KEY)")
        db.executemany("INSERT OR IGNORE INTO wanted_games(g) VALUES (?)",
                       ((game_id,) for game_id in game_ids))
        owners: dict[int, list[int]] = {}
        finishes: dict[int, int] = {}
        for game_id, pid, finish in db.execute(
                "SELECT o.g,o.pid,g.finish FROM owners o "
                "JOIN wanted_games w ON w.g=o.g LEFT JOIN games g ON g.g=o.g"):
            owners.setdefault(int(game_id), []).append(int(pid))
            if finish is not None:
                finishes[int(game_id)] = int(finish)
        metadata = {game_id: (owners.get(game_id, []), finishes.get(game_id, 0))
                    for game_id in game_ids}
        missing = sum(not value[0] or not value[1] for value in metadata.values())
        if missing:
            raise ValueError(f"metadata DB is missing participants or finish times for {missing}/{len(game_ids)} requested games")
        return metadata
    finally:
        db.close()


def opponent_and_gap(rows: np.ndarray,
                     metadata: dict[int, tuple[list[int], int]]) -> tuple[np.ndarray, np.ndarray]:
    repeated = np.zeros(len(rows), dtype=bool)
    gaps = np.zeros(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        target_game = int(row["g"])
        focal_player = int(row["pid"])
        previous_game = int(row["hist"][-1])
        target_players, _ = metadata[target_game]
        previous_players, previous_finish = metadata[previous_game]
        target_opponents = [pid for pid in target_players if pid != focal_player]
        previous_opponents = [pid for pid in previous_players if pid != focal_player]
        if len(target_opponents) != 1 or len(previous_opponents) != 1:
            raise ValueError(f"could not resolve one opponent for view {target_game}/{focal_player}")
        repeated[i] = target_opponents[0] == previous_opponents[0]
        gaps[i] = int(row["t"]) - previous_finish
    if np.any(gaps <= 0):
        raise ValueError("nonpositive time gap between previous game finish and target start")
    return repeated, gaps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-db", type=Path,
        help="2026 source SQLite with games and owners; required for opponent/time groups")
    args = parser.parse_args()
    manifest = json.loads((TEST_ROOT / "manifest.json").read_text(encoding="utf-8"))
    buckets = {band: readbin(ROOT / manifest["rating_buckets"][band]["file"]) for band in BANDS}
    metadata = load_owner_metadata(args.metadata_db, list(buckets.values())) if args.metadata_db else None
    output = []
    metadata_audit = {"requested": bool(args.metadata_db), "db": str(args.metadata_db) if args.metadata_db else None,
                      "available": metadata is not None}
    validation_rows = readbin(ROOT / "datasets/experiments/gall_seed42_v1/valid.bin")
    for model_id in MODELS:
        probabilities = load_predictions(prediction_path(model_id, "validation", None), validation_rows)
        output.append({"model_id": model_id, "split": "2025-10", "rating_band": "all",
                       "group": "all", **summarize(validation_rows, probabilities)})
    for band, rows in buckets.items():
        if len(rows) != 150_000:
            raise ValueError(f"unexpected view count in {band}: {len(rows)}")
        repeated, gaps = opponent_and_gap(rows, metadata) if metadata is not None else (None, None)
        for model_id in MODELS:
            probabilities = load_predictions(prediction_path(model_id, "2026", band), rows)
            overall = summarize(rows, probabilities)
            output.append({"model_id": model_id, "split": "2026", "rating_band": band,
                           "group": "all", **overall})
            if metadata is not None:
                output.append({"model_id": model_id, "split": "2026", "rating_band": band,
                    "group": "different_previous_opponent", **summarize(rows, probabilities, ~repeated)})
                for lo, hi, label in GAP_BINS:
                    mask = gaps >= lo
                    if hi is not None:
                        mask &= gaps < hi
                    output.append({"model_id": model_id, "split": "2026", "rating_band": band,
                        "group": f"gap_{label}", **summarize(rows, probabilities, mask)})
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ("model_id", "split", "rating_band", "group", "games", "views", "log_loss",
              "draw_component", "winner_component", "draw_brier", "draw_loss_on_draws",
              "draw_loss_on_decisives", "draw_rate", "mean_predicted_draw")
    with (OUT / "analysis.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    with (OUT / "analysis_2026.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(row for row in output if row["split"] == "2026")
    metadata_audit["all_view_rows"] = sum(len(rows) for rows in buckets.values())
    metadata_audit["models"] = list(MODELS)
    (OUT / "analysis_2026.json").write_text(json.dumps(metadata_audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(output), "metadata": metadata_audit}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
