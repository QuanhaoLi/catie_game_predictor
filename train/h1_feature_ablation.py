"""Train and evaluate four single-history Gall feature/lag ablations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_processing.pack import readbin


ROOT = Path(__file__).resolve().parents[1]
WIDTH = 52
LAYERS = 3
HEADS = 4
FFN = 208
DROPOUT = 0.1
EXPECTED_PARAMETERS = 102_443
EXPECTED_TRAIN_VIEWS = 3_144_015
EXPECTED_VALID_VIEWS = 311_077

# Token positions refer to the original Gall AR3 sequence. Missing feature
# tokens are omitted, while the retained tokens keep their original positions.
TOKENS = {
    "H1-ResultOnly": (("result", 14, 44), ("diff", 15, 45), ("mean", 15, 46)),
    "H1-RatingOnly": (("diff", 14, 42), ("mean", 14, 43), ("diff", 15, 45), ("mean", 15, 46)),
    "H1-Lag2": (("diff", 13, 39), ("mean", 13, 40), ("result", 13, 41),
                ("diff", 15, 45), ("mean", 15, 46)),
    "H1-Lag5": (("diff", 10, 30), ("mean", 10, 31), ("result", 10, 32),
                ("diff", 15, 45), ("mean", 15, 46)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class H1WDL(nn.Module):
    """Gall-sized causal Transformer with an explicit sparse AR3 token view."""

    def __init__(self, model_id: str):
        super().__init__()
        if model_id not in TOKENS:
            raise ValueError(f"unknown H1 model: {model_id}")
        self.model_id = model_id
        self.spec = TOKENS[model_id]
        self.diff_projection = nn.Linear(1, WIDTH)
        self.mean_projection = nn.Linear(1, WIDTH)
        self.result_embedding = nn.Embedding(3, WIDTH)
        self.position = nn.Parameter(torch.randn(1, 47, WIDTH) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(WIDTH, HEADS, FFN, dropout=DROPOUT,
                activation="gelu", batch_first=True, norm_first=True)
            for _ in range(LAYERS)
        ])
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, 3)

    def forward(self, diff: torch.Tensor, mean: torch.Tensor,
                outcome: torch.Tensor) -> torch.Tensor:
        embedded = []
        absolute_positions = []
        for kind, index, position in self.spec:
            if kind == "diff":
                token = self.diff_projection(diff[:, index:index + 1].unsqueeze(-1))
            elif kind == "mean":
                token = self.mean_projection(mean[:, index:index + 1].unsqueeze(-1))
            else:
                token = self.result_embedding(outcome[:, index].long()).unsqueeze(1)
            embedded.append(token)
            absolute_positions.append(position)
        sequence = torch.cat(embedded, dim=1)
        positions = torch.as_tensor(absolute_positions, device=sequence.device)
        sequence = sequence + self.position.index_select(1, positions)
        length = sequence.shape[1]
        causal = torch.triu(torch.ones(length, length, dtype=torch.bool,
                                       device=sequence.device), diagonal=1)
        for layer in self.blocks:
            sequence = layer(sequence, src_mask=causal)
        return self.head(self.norm(sequence[:, -1]))


def _moments(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    sums = np.zeros(2, dtype=np.float64)
    squares = np.zeros(2, dtype=np.float64)
    count = 0
    for start in range(0, len(train), 65_536):
        target = np.asarray(train[start:start + 65_536]["x"][:, 15, :2], dtype=np.float64)
        sums += target.sum(axis=0)
        squares += np.square(target).sum(axis=0)
        count += len(target)
    mean = sums / count
    sd = np.sqrt(np.maximum(squares / count - np.square(mean), 0.0))
    sd[sd < 1e-6] = 1.0
    return mean.astype(np.float32), sd.astype(np.float32)


def _batch_inputs(rows: np.ndarray, mu: np.ndarray, sd: np.ndarray,
                  device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = rows["x"]
    diff = (x[:, :, 0].astype(np.float32) - mu[0]) / sd[0]
    mean = (x[:, :, 1].astype(np.float32) - mu[1]) / sd[1]
    outcome = x[:, :15, 2:5].argmax(axis=2).astype(np.int64)
    return (torch.from_numpy(diff).to(device), torch.from_numpy(mean).to(device),
            torch.from_numpy(outcome).to(device))


def _validate_pack(train: np.ndarray, valid: np.ndarray) -> None:
    for name, rows in (("train", train), ("validation", valid)):
        for start in range(0, len(rows), 65_536):
            x = rows[start:start + 65_536]["x"]
            if not np.all(x[:, 15, 2:5] == 0):
                raise ValueError(f"{name}: current-game result is not masked")
            if not np.all(x[:, :15, 2:5].sum(axis=2) == 1):
                raise ValueError(f"{name}: history result is not one-hot")
    if np.intersect1d(np.unique(train["g"]), np.unique(valid["g"])).size:
        raise ValueError("training and October validation target games overlap")


@torch.no_grad()
def predict(model: H1WDL, rows: np.ndarray, mu: np.ndarray, sd: np.ndarray,
            device: torch.device, batch_size: int = 4096) -> np.ndarray:
    model.eval()
    result = []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        inputs = _batch_inputs(chunk, mu, sd, device)
        result.append(torch.softmax(model(*inputs), dim=1).cpu().numpy())
    return np.concatenate(result, axis=0)


def metrics(rows: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    y = rows["y"].astype(np.int64)
    _, inverse, counts = np.unique(rows["g"], return_inverse=True, return_counts=True)
    view_weight = 1.0 / counts[inverse]
    loss = -np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1.0))
    one_hot = np.eye(3, dtype=np.float64)[y]
    brier = np.square(probabilities - one_hot).sum(axis=1)
    confusion = np.zeros((3, 3), dtype=np.float64)
    np.add.at(confusion, (y, probabilities.argmax(axis=1)), view_weight)
    tp = np.diag(confusion)
    denom = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(3), where=denom > 0)
    draw_recall = float(confusion[1, 1] / confusion[1].sum()) if confusion[1].sum() else 0.0
    return {
        "games": int(len(counts)), "views": int(len(rows)),
        "log_loss": float(np.bincount(inverse, weights=loss * view_weight).mean()),
        "brier": float(np.bincount(inverse, weights=brier * view_weight).mean()),
        "accuracy": float(np.bincount(inverse,
            weights=(probabilities.argmax(axis=1) == y) * view_weight).mean()),
        "macro_f1": float(f1.mean()), "draw_recall": draw_recall,
        "confusion_game_weighted": confusion.tolist(),
    }


def write_predictions(path: Path, rows: np.ndarray, probabilities: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("g", "side", "eid", "t", "y", "pW", "pD", "pL"))
        for row, prob in zip(rows, probabilities):
            writer.writerow((int(row["g"]), int(row["side"]), int(row["eid"]),
                int(row["t"]), int(row["y"]), *map(float, prob)))


def fit(config_path: Path, device_name: str = "cuda:0") -> None:
    config_path = config_path if config_path.is_absolute() else ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device(device_name)
    if device.type == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("expose exactly one approved V100 through CUDA_VISIBLE_DEVICES")
    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    train_path = ROOT / config["data"]["train"]
    valid_path = ROOT / config["data"]["validation"]
    train, valid = readbin(train_path), readbin(valid_path)
    if len(train) != EXPECTED_TRAIN_VIEWS or len(valid) != EXPECTED_VALID_VIEWS:
        raise ValueError(f"Gall pack count mismatch: {len(train)} / {len(valid)}")
    _validate_pack(train, valid)
    train_hash, valid_hash = sha256(train_path), sha256(valid_path)
    config_hash = sha256(config_path)
    mu, sd = _moments(train)
    model = H1WDL(config["model_id"]).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != EXPECTED_PARAMETERS:
        raise AssertionError(f"parameter count {parameters} != {EXPECTED_PARAMETERS}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, foreach=False)

    output = ROOT / config["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    meta_path = output / "meta.json"
    complete_path = output / "training_complete.json"
    latest_path = output / "latest.pt"
    meta = {"model_id": config["model_id"], "config": config,
            "config_sha256": config_hash, "train_sha256": train_hash,
            "validation_sha256": valid_hash, "parameters": parameters,
            "device": str(device), "gpu_uuid": os.environ.get("AR3_GPU_UUID", "")}
    if meta_path.exists() and json.loads(meta_path.read_text()) != meta:
        raise ValueError("existing run metadata differs from this config or data")
    if complete_path.exists():
        print("already complete", config["model_id"], flush=True)
        return
    atomic_json(meta_path, meta)

    rng = np.random.default_rng(seed)
    best_loss = math.inf
    best_epoch = 0
    stale = 0
    start_epoch = 1
    if latest_path.exists():
        state = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng_state"]
        best_loss, best_epoch, stale = state["best_loss"], state["best_epoch"], state["stale"]
        start_epoch = int(state["epoch"]) + 1
        print("RESUME", config["model_id"], "next_epoch", start_epoch, flush=True)

    history_path = output / "history.csv"
    if not history_path.exists():
        with history_path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(("epoch", "train_loss", "validation_log_loss", "validation_accuracy"))
    batch_size = int(config["training"]["batch_size"])
    epochs = int(config["training"]["epochs"])
    patience = int(config["training"]["patience"])
    steps = math.ceil(len(train) / batch_size)
    print("START", config["model_id"], "views", len(train), "steps_per_epoch", steps,
          "batch", batch_size, "parameters", parameters, "positions",
          [x[2] for x in TOKENS[config["model_id"]]], flush=True)

    last_epoch = start_epoch - 1
    for epoch in range(start_epoch, epochs + 1):
        last_epoch = epoch
        model.train()
        order = rng.permutation(len(train))
        total_loss = 0.0
        seen = 0
        for begin in range(0, len(order), batch_size):
            rows = train[order[begin:begin + batch_size]]
            d, m, outcome = _batch_inputs(rows, mu, sd, device)
            target = torch.as_tensor(rows["y"].astype(np.int64), device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(d, m, outcome)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += float(loss.detach()) * len(rows)
            seen += len(rows)

        valid_prob = predict(model, valid, mu, sd, device)
        valid_metrics = metrics(valid, valid_prob)
        train_loss = total_loss / seen
        with history_path.open("a", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow((epoch, train_loss, valid_metrics["log_loss"], valid_metrics["accuracy"]))
        print("EPOCH", epoch, "train_loss", f"{train_loss:.7f}",
              "valid_ll", f"{valid_metrics['log_loss']:.9f}",
              "valid_acc", f"{valid_metrics['accuracy']:.7f}", flush=True)
        if valid_metrics["log_loss"] < best_loss - 1e-7:
            best_loss, best_epoch, stale = valid_metrics["log_loss"], epoch, 0
            torch.save({"model": model.state_dict(), "mu": mu, "sd": sd,
                "config": config, "best_epoch": best_epoch, "validation": valid_metrics},
                output / "model.pt")
            write_predictions(output / "validation_predictions.csv", valid, valid_prob)
        else:
            stale += 1
        temporary = latest_path.with_name("latest.pt.tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "rng_state": rng.bit_generator.state, "epoch": epoch,
            "best_loss": best_loss, "best_epoch": best_epoch, "stale": stale}, temporary)
        os.replace(temporary, latest_path)
        if stale >= patience:
            break

    final = {**meta, "best_epoch": best_epoch, "best_validation_log_loss": best_loss,
        "epochs_run": last_epoch, "train_views": len(train), "validation_views": len(valid),
        "rating_policy": "mixed_rating_proxy_v1", "status": "complete"}
    atomic_json(complete_path, final)
    print("COMPLETE", json.dumps(final), flush=True)


def evaluate(checkpoint_path: Path, data_path: Path, output: Path,
             device_name: str = "cuda:0") -> dict[str, object]:
    checkpoint_path = checkpoint_path if checkpoint_path.is_absolute() else ROOT / checkpoint_path
    data_path = data_path if data_path.is_absolute() else ROOT / data_path
    output = output if output.is_absolute() else ROOT / output
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    device = torch.device(device_name)
    if device.type == "cuda" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError("expose exactly one approved V100 through CUDA_VISIBLE_DEVICES")
    model = H1WDL(config["model_id"])
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    rows = readbin(data_path)
    probabilities = predict(model, rows, np.asarray(checkpoint["mu"], dtype=np.float32),
                            np.asarray(checkpoint["sd"], dtype=np.float32), device)
    result = {"model_id": config["model_id"], "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path), "data": str(data_path),
        "data_sha256": sha256(data_path), "device": str(device),
        "history_tokens": list(TOKENS[config["model_id"]]), "metrics": metrics(rows, probabilities)}
    output.mkdir(parents=True, exist_ok=False)
    write_predictions(output / "predictions.csv", rows, probabilities)
    atomic_json(output / "metrics.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit_parser = sub.add_parser("fit")
    fit_parser.add_argument("--config", type=Path, required=True)
    fit_parser.add_argument("--device", default="cuda:0")
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--data", type=Path, required=True)
    eval_parser.add_argument("--out", type=Path, required=True)
    eval_parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.command == "fit":
        fit(args.config, args.device)
    else:
        print(json.dumps(evaluate(args.checkpoint, args.data, args.out, args.device), indent=2), flush=True)


if __name__ == "__main__":
    main()
