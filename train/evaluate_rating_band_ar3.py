"""Evaluate a frozen N15U checkpoint on a packed rating-band holdout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data_processing.pack import readbin
from train.rating_band_ar3 import N15WDL, _metrics, _predict, _write_predictions, sha256


def evaluate(checkpoint_path, data_path, out_dir, device_name="cpu"):
    checkpoint_path, data_path, out_dir = map(Path, (checkpoint_path, data_path, out_dir))
    if out_dir.exists():
        raise FileExistsError("evaluation output already exists: " + str(out_dir))
    data = readbin(data_path)
    device = torch.device(device_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    architecture = checkpoint.get("config", {}).get("architecture", {})
    history_length = int(architecture.get("history_length", 15))
    model = N15WDL(width=architecture.get("width", 32),
        layers=architecture.get("layers", 3), heads=architecture.get("heads", 4),
        ffn=architecture.get("ffn", 128), dropout=architecture.get("dropout", 0.1),
        history_length=history_length)
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    probabilities = _predict(model, data, checkpoint["mu"], checkpoint["sd"], device,
                             history_length=history_length)
    metrics = _metrics(data, probabilities)
    labels = data["y"].astype(np.int64)
    _, inverse, views_per_game = np.unique(data["g"], return_inverse=True, return_counts=True)
    view_weight = 1.0 / views_per_game[inverse]
    one_hot = np.eye(3, dtype=np.float64)[labels]
    per_view_brier = np.square(probabilities - one_hot).sum(axis=1)
    metrics["brier"] = float(np.bincount(inverse, weights=per_view_brier * view_weight).mean())
    prediction = probabilities.argmax(axis=1)
    confusion = np.zeros((3, 3), dtype=np.float64)
    np.add.at(confusion, (labels, prediction), view_weight)
    true_positive = np.diag(confusion)
    denominator = 2 * true_positive + confusion.sum(axis=0) - true_positive + confusion.sum(axis=1) - true_positive
    class_f1 = np.divide(2 * true_positive, denominator, out=np.zeros(3), where=denominator > 0)
    metrics["macro_f1"] = float(class_f1.mean())
    metrics["draw_recall"] = float(confusion[1, 1] / confusion[1].sum())
    metrics["confusion_game_weighted"] = confusion.tolist()
    out_dir.mkdir(parents=True)
    _write_predictions(out_dir / "predictions.csv", data, probabilities)
    result = {"checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
        "data": str(data_path), "data_sha256": sha256(data_path), "device": str(device),
        "metrics": metrics, "rating_policy": "mixed_rating_proxy_v1",
        "history_length": history_length,
        "note": "game-equal metrics over each target's player-view predictions"}
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    evaluate(args.checkpoint, args.data, args.out, args.device)


if __name__ == "__main__":
    main()
