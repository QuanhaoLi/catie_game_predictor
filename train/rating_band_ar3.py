"""Train one small causal Transformer on a single focal-rating band."""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_processing.pack import readbin


ROOT = Path(__file__).resolve().parents[1]
WIDTH = 32
LAYERS = 3
HEADS = 4
FFN = 128
DROPOUT = 0.1
HISTORY = 15
PARAMETERS = 40003
SEED = 42


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class N15WDL(nn.Module):
    """The existing 40k-parameter N architecture with 15 history games."""
    def __init__(self, width=WIDTH, layers=LAYERS, heads=HEADS, ffn=FFN, dropout=DROPOUT):
        super().__init__()
        self.width = int(width)
        self.diff_projection = nn.Linear(1, self.width)
        self.mean_projection = nn.Linear(1, self.width)
        self.result_embedding = nn.Embedding(3, self.width)
        self.position = nn.Parameter(torch.randn(1, 47, self.width) * 0.02)
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(self.width, int(heads), int(ffn), dropout=float(dropout),
                activation="gelu", batch_first=True, norm_first=True)
            for _ in range(int(layers))
        ])
        self.norm = nn.LayerNorm(self.width)
        self.head = nn.Linear(self.width, 3)

    def token_embeddings(self, diff, mean, result):
        if diff.ndim != 2 or diff.shape[1] != 16 or mean.shape != diff.shape:
            raise ValueError("diff and mean must have shape [batch, 16]")
        if result.shape != (len(diff), 15):
            raise ValueError("result must contain the previous 15 W/D/L values")
        d = self.diff_projection(diff.unsqueeze(-1))
        m = self.mean_projection(mean.unsqueeze(-1))
        r = self.result_embedding(result.long())
        history = torch.stack((d[:, :15], m[:, :15], r), dim=2).reshape(len(diff), 45, self.width)
        target = torch.stack((d[:, 15], m[:, 15]), dim=1)
        return torch.cat((history, target), dim=1)

    def forward(self, diff, mean, result):
        x = self.token_embeddings(diff, mean, result)
        x = x + self.position
        causal = torch.triu(torch.ones(47, 47, dtype=torch.bool, device=x.device), diagonal=1)
        for layer in self.blocks:
            x = layer(x, src_mask=causal)
        return self.head(self.norm(x[:, -1]))


def _normalize(rows, mu, sd):
    x = rows["x"]
    diff = (x[:, :, 0].astype(np.float32) - mu[0]) / sd[0]
    mean = (x[:, :, 1].astype(np.float32) - mu[1]) / sd[1]
    result = x[:, :15, 2:5].argmax(axis=-1).astype(np.int64)
    return diff, mean, result


def _moments(data):
    sums = np.zeros(2, dtype=np.float64)
    squares = np.zeros(2, dtype=np.float64)
    count = 0
    for start in range(0, len(data), 65_536):
        target = np.asarray(data[start:start + 65_536]["x"][:, 15, :2], dtype=np.float64)
        sums += target.sum(axis=0)
        squares += np.square(target).sum(axis=0)
        count += len(target)
    mu = sums / count
    sd = np.sqrt(np.maximum(squares / count - np.square(mu), 0.0))
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


@torch.no_grad()
def _predict(model, data, mu, sd, device, batch_size=2048):
    model.eval()
    chunks = []
    for start in range(0, len(data), batch_size):
        rows = data[start:start + batch_size]
        diff, mean, result = _normalize(rows, mu, sd)
        logits = model(torch.from_numpy(diff).to(device), torch.from_numpy(mean).to(device),
                       torch.from_numpy(result).to(device))
        chunks.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _metrics(data, probabilities):
    y = data["y"].astype(np.int64)
    loss = -np.log(np.clip(probabilities[np.arange(len(y)), y], 1e-15, 1.0))
    _, inverse, counts = np.unique(data["g"], return_inverse=True, return_counts=True)
    game_equal_ll = float(np.bincount(inverse, weights=loss / counts[inverse]).mean())
    accuracy = float(np.bincount(inverse,
        weights=(probabilities.argmax(axis=1) == y).astype(np.float64) / counts[inverse]).mean())
    return {"games": int(len(counts)), "views": int(len(data)),
            "log_loss": game_equal_ll, "accuracy": accuracy}


def _write_predictions(path, data, probabilities):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("g", "side", "t", "y", "pW", "pD", "pL"))
        for row, p in zip(data, probabilities):
            writer.writerow((int(row["g"]), int(row["side"]), int(row["t"]), int(row["y"]),
                             float(p[0]), float(p[1]), float(p[2])))


def fit(config_path, device_name="cpu"):
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    config = json.loads(config_path.read_text(encoding="utf-8"))
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type == "cuda" and torch.cuda.device_count() != 1:
        raise RuntimeError("expose exactly one approved GPU with CUDA_VISIBLE_DEVICES")

    train_path = ROOT / config["data"]["train"]
    valid_path = ROOT / config["data"]["validation"]
    train = readbin(train_path)
    valid = readbin(valid_path)
    low, high = map(int, config["rating_band"])
    for name, data in (("train", train), ("validation", valid)):
        if not np.all((data["r"] >= low) & (data["r"] < high)):
            raise ValueError(name + ": sample outside configured rating band")
        if not np.all(data["x"][:, 15, 2:5] == 0):
            raise ValueError(name + ": target result is not masked")
        if not np.all(data["x"][:, :15, 2:5].sum(axis=2) == 1):
            raise ValueError(name + ": historical outcomes are not one-hot")
    if np.intersect1d(np.unique(train["g"]), np.unique(valid["g"])).size:
        raise ValueError("training and validation target game IDs overlap")

    out = ROOT / config["output_dir"]
    if out.exists():
        raise FileExistsError("run output already exists; choose a fresh output directory")
    out.mkdir(parents=True)
    mu, sd = _moments(train)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    architecture = config["architecture"]
    model = N15WDL(width=architecture["width"], layers=architecture["layers"],
                   heads=architecture["heads"], ffn=architecture["ffn"],
                   dropout=architecture["dropout"]).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != int(architecture["parameters"]):
        raise AssertionError(("parameter count", parameters, architecture["parameters"]))
    optimizer = torch.optim.AdamW(model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]), foreach=False)
    batch_size = int(config["training"]["batch_size"])
    epochs = int(config["training"]["epochs"])
    patience = int(config["training"]["early_stop_patience_epochs"])
    rng = np.random.default_rng(SEED)
    best_loss = math.inf
    best_epoch = 0
    stale = 0
    history_path = out / "history.csv"
    with history_path.open("w", newline="", encoding="utf-8") as handle:
        logger = csv.writer(handle)
        logger.writerow(("epoch", "train_loss", "validation_log_loss", "validation_accuracy"))
        for epoch in range(1, epochs + 1):
            model.train()
            permutation = rng.permutation(len(train))
            loss_total = 0.0
            seen = 0
            for start in range(0, len(permutation), batch_size):
                rows = train[permutation[start:start + batch_size]]
                diff, mean, result = _normalize(rows, mu, sd)
                target = torch.as_tensor(rows["y"].astype(np.int64), device=device)
                d = torch.from_numpy(diff).to(device)
                m = torch.from_numpy(mean).to(device)
                r = torch.from_numpy(result).to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(d, m, r)
                loss = F.cross_entropy(logits, target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                loss_total += float(loss.detach()) * len(rows)
                seen += len(rows)
            probabilities = _predict(model, valid, mu, sd, device)
            metrics = _metrics(valid, probabilities)
            train_loss = loss_total / max(1, seen)
            logger.writerow((epoch, train_loss, metrics["log_loss"], metrics["accuracy"]))
            handle.flush()
            print("EPOCH", epoch, "train_loss", round(train_loss, 6),
                  "valid_ll", round(metrics["log_loss"], 6),
                  "valid_acc", round(metrics["accuracy"], 6), flush=True)
            if metrics["log_loss"] < best_loss - 1e-7:
                best_loss = metrics["log_loss"]
                best_epoch = epoch
                stale = 0
                torch.save({"model": model.state_dict(), "mu": mu, "sd": sd,
                            "config": config, "best_epoch": best_epoch,
                            "validation": metrics}, out / "model.pt")
                _write_predictions(out / "validation_predictions.csv", valid, probabilities)
            else:
                stale += 1
                if stale >= patience:
                    print("EARLY_STOP", epoch, "best_epoch", best_epoch, flush=True)
                    break

    meta = {"model_id": config["model_id"], "series": config.get("series", "N"),
        "architecture": config["architecture"]["name"],
        "parameters": parameters, "seed": SEED, "rating_band": config["rating_band"],
        "history_length": HISTORY, "train_views": len(train), "validation_views": len(valid),
        "train_games": int(np.unique(train["g"]).size),
        "validation_games": int(np.unique(valid["g"]).size),
        "train_players": int(np.unique(train["pid"]).size),
        "validation_players": int(np.unique(valid["pid"]).size),
        "train_sha256": sha256(train_path), "validation_sha256": sha256(valid_path),
        "config_sha256": sha256(config_path), "best_epoch": best_epoch,
        "best_validation_log_loss": best_loss, "rating_policy": "mixed_rating_proxy_v1",
        "device": str(device), "physical_gpu_uuid": os.environ.get("AR3_GPU_UUID", "")}
    atomic_json(out / "meta.json", meta)
    atomic_json(out / "training_complete.json", {"status": "complete", **meta})
    print("COMPLETE", json.dumps(meta), flush=True)
    return meta


def self_test():
    torch.manual_seed(SEED)
    model = N15WDL()
    if sum(parameter.numel() for parameter in model.parameters()) != PARAMETERS:
        raise AssertionError("N15 parameter count mismatch")
    diff = torch.zeros((2, 16))
    mean = torch.zeros((2, 16))
    result = torch.zeros((2, 15), dtype=torch.long)
    logits = model(diff, mean, result)
    if tuple(logits.shape) != (2, 3):
        raise AssertionError("N15 output shape mismatch")
    F.cross_entropy(logits, torch.tensor([0, 2])).backward()
    print("PASS: N15U has 40,003 parameters and supports forward/backward", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiments/rating_band_500_1000_seed42.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        fit(args.config, args.device)


if __name__ == "__main__":
    main()
