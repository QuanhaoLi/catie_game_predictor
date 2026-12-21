"""Score the frozen AR3 M/N checkpoints on the three requested cohorts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from data_processing.pack import ROW, readbin
from stats_baseline.elo import higher_rated_side, elo400_expected_score
from train_transformer.M_N_model.ar3 import AR3WDL, CONFIG_DIR as MN_CONFIG_DIR, load_model_config, sha256

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs/ar3_seed42"
REPORTS = ROOT / "reports/ar3_seed42"
TT25_INPUT = ROOT / "reports/leaderboard_2025_titled_only_seed42_v2/inputs/valid_titled_only.bin"
TT25_BASELINES = ROOT / "reports/leaderboard_2025_titled_only_seed42_v2/pred"
REGULAR_INPUT = ROOT / "Blitz_2025_3p0_10k/balanced.bin"
REGULAR_BASELINES = ROOT / "reports/regular_3p0_10k_seed42/pred"
TT26_INPUT = ROOT / "datasets/tt2026_v1_interim_round11_eligible"
BASELINE_CONFIGS = ROOT / "stats_baseline/configs"
BASELINE_RUNS = ROOT / "runs/baselines_seed42"
AR3_IDS = tuple(f"{series}{h}{mode}" for series in "MN"
                for h in (15, 10, 5, 0) for mode in "ULEC")
BASELINE_PROB_IDS = ("B1", "B2", "B4", "B5", "B6", "B7")
TT_BASELINE_IDS = ("B0a", "B0b", *BASELINE_PROB_IDS)
REGULAR_BASELINE_IDS = ("B0a", "B2", "B6")
PROBS = ("pW", "pD", "pL")
EXPECTED_TT25 = (7204, 8462, 1258)
EXPECTED_TT26 = (94352, 173524, 79172)
EXPECTED_REGULAR = (10000, 10000, 0)


def _safe_sha(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return sha256(path) if path.is_file() else None


def _repo_path(path):
    if not path:
        return ""
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _bundle_from_bin(path):
    data = readbin(path)
    side = data["side"].astype(np.int8, copy=False)
    y_white = np.where(side == 0, data["y"], 2 - data["y"]).astype(np.int64)
    return {"source_path": Path(path), "x": data["x"], "records": data,
            "games": data["g"].astype(np.int64, copy=False),
            "side": side, "events": data["eid"].astype(np.int64, copy=False),
            "times": data["t"].astype(np.int64, copy=False), "y_white": y_white}


def _features_from_bin(path):
    """Load inference fields only; do not touch labels during precomputation."""
    data = readbin(path)
    return {"source_path": Path(path), "x": data["x"],
        "games": data["g"].astype(np.int64, copy=False),
        "side": data["side"].astype(np.int8, copy=False),
        "events": data["eid"].astype(np.int64, copy=False),
        "times": data["t"].astype(np.int64, copy=False)}


def _features_2026(path):
    """Read only the test feature index and feature bytes, never test labels."""
    root = Path(path)
    manifest_path = root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("dataset_version") != "tt2026_v1" or manifest.get("rating_policy") != "lagged_both_v1":
        raise ValueError("unexpected TT2026 dataset version or rating policy")
    if manifest.get("snapshot_status") == "partial_not_final":
        partial = json.loads((root / "partial_snapshot.json").read_text())
        if partial.get("status") != "partial_snapshot_not_final":
            raise ValueError("partial TT2026 snapshot provenance marker is missing")
    files = manifest.get("files", {})
    for rel in ("metadata/sample_index.parquet", "samples/test.bin"):
        info = files.get(rel)
        p = root / rel
        if not info or not p.is_file() or p.stat().st_size != info["bytes"] or sha256(p) != info["sha256"]:
            raise ValueError("TT2026 feature manifest mismatch: " + rel)
    index = pd.read_parquet(root / "metadata/sample_index.parquet")
    if index.sample_id.duplicated().any():
        raise ValueError("duplicate sample_id in TT2026 feature index")
    test = index.loc[index.split == "test"].sort_values("view_index").reset_index(drop=True)
    if len(test) != 173524 or test.view_index.tolist() != list(range(len(test))):
        raise ValueError("TT2026 test feature view count/index differs from requested snapshot")
    if not (test.rating_policy == "lagged_both_v1").all() or not (test.data_version == "tt2026_v1").all():
        raise ValueError("TT2026 test feature policy/version mismatch")
    feature_path = root / "samples/test.bin"
    if feature_path.stat().st_size != len(test) * 16 * 7 * 4:
        raise ValueError("TT2026 test feature byte count mismatch")
    x = np.memmap(feature_path, dtype="<f4", mode="r", shape=(len(test), 16, 7))
    if not np.isfinite(x).all() or np.any(x[:, 15, 2:5] != 0):
        raise ValueError("TT2026 feature contains invalid or target-result data")
    side = np.where(test.perspective.to_numpy() == "black", 1, 0).astype(np.int8)
    return {"source_path": feature_path, "x": x,
        "games": test.game_id.to_numpy(dtype=np.int64), "side": side,
        "events": test.event_id.to_numpy(dtype=np.int64),
        "times": test.target_start_time.to_numpy(dtype=np.int64),
        "partial": manifest.get("snapshot_status") == "partial_not_final",
        "manifest_sha256": sha256(manifest_path)}


def _base_frame(bundle):
    frame = pd.DataFrame({"g": bundle["games"], "side": bundle["side"],
        "eid": bundle["events"], "t": bundle["times"], "y_white": bundle["y_white"]})
    if frame.duplicated(["g", "side"]).any():
        raise ValueError("evaluation bundle has duplicate (g, side) keys")
    paired = frame.groupby("g")[["eid", "t", "y_white"]].nunique()
    if (paired != 1).any().any():
        raise ValueError("paired views disagree on event, time, or result")
    counts = frame.groupby("g").size()
    if not counts.isin((1, 2)).all():
        raise ValueError("every target game must have one or two views")
    return frame


def _check_count(bundle, expected, label):
    frame = _base_frame(bundle)
    games = frame.g.nunique()
    views = len(frame)
    dual = int((frame.groupby("g").size() == 2).sum())
    actual = (games, views, dual)
    if actual != expected:
        raise ValueError(f"{label} expected games/views/dual {expected}, got {actual}")
    return frame


def _aligned_prob(path, frame):
    path = Path(path)
    saved = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
    if len(saved) != len(frame):
        raise ValueError(f"{path}: prediction row count differs from target package")
    if saved.duplicated(["g", "side"]).any():
        raise ValueError(f"{path}: duplicate prediction keys")
    saved = saved.set_index(["g", "side"]).reindex(
        pd.MultiIndex.from_frame(frame[["g", "side"]]))
    for col in ("eid", "t", "y_white"):
        if col not in saved:
            if col == "eid" and frame.eid.eq(0).all():
                continue
            raise ValueError(f"{path}: prediction is missing {col}")
        if not np.array_equal(saved[col].to_numpy(), frame[col].to_numpy()):
            raise ValueError(f"{path}: prediction {col} differs from target package")
    p = saved.loc[:, list(PROBS)].to_numpy(dtype=np.float64)
    _check_prob(p, path)
    return p


def _check_prob(p, name):
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
        or (p < 0).any() or (p > 1).any()
        or np.max(np.abs(p.sum(axis=1) - 1), initial=0) > 1e-6):
        raise ValueError(f"{name}: invalid W/D/L probability matrix")


def _predict_ar3(model_id, bundle, device):
    out = RUNS / model_id
    complete = json.loads((out / "training_complete.json").read_text())
    meta = json.loads((out / "meta.json").read_text())
    if complete.get("status") != "complete" or complete.get("model_id") != model_id:
        raise ValueError(f"{model_id}: checkpoint is not marked complete")
    model_ckpt = torch.load(out / "model.pt", map_location="cpu", weights_only=True)
    series = model_id[0]
    h = int(model_id[1:-1])
    model = AR3WDL(int(meta["width"]), int(meta["layers"]), int(meta["heads"]),
        int(meta["ffn"]), float(meta["dropout"]), h).to(device)
    model.load_state_dict(model_ckpt["model"], strict=True)
    model.eval()
    mu = np.asarray(meta["mu"], dtype=np.float32)
    sd = np.asarray(meta["sd"], dtype=np.float32)
    if mu.shape != (2,) or sd.shape != (2,) or (sd <= 0).any():
        raise ValueError(f"{model_id}: invalid two-column AR3 normalizer")
    x = bundle["x"]
    if x.ndim != 3 or x.shape[1:] != (16, 7):
        raise ValueError(f"{model_id}: expected [N,16,7] packed input")
    if not np.isfinite(x).all() or np.any(x[:, 15, 2:5] != 0):
        raise ValueError(f"{model_id}: target result leaked into input")
    p = []
    with torch.no_grad():
        for start in range(0, len(x), 1024):
            whole = np.asarray(x[start:start + 1024], dtype=np.float32)
            historical_results = whole[:, :15, 2:5]
            if not np.isin(historical_results, (0, 1)).all() or not np.equal(
                historical_results.sum(axis=-1), 1).all():
                raise ValueError(f"{model_id}: historical outcome token is not one-hot")
            q = whole[:, 15 - h:16]
            diff = (q[:, :, 0] - mu[0]) / sd[0]
            mean = (q[:, :, 1] - mu[1]) / sd[1]
            result = q[:, :h, 2:5].argmax(axis=-1).astype(np.int64)
            z = model(torch.from_numpy(diff).to(device), torch.from_numpy(mean).to(device),
                      torch.from_numpy(result).to(device))
            p.append(torch.softmax(z, dim=1).cpu().double().numpy())
    own = np.concatenate(p)
    _check_prob(own, model_id + " own-perspective")
    side = bundle["side"]
    white = own.copy()
    black = side == 1
    white[black] = white[black, ::-1]
    return white


class _B7MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 384), nn.GELU(), nn.Dropout(.1),
            nn.Linear(384, 384), nn.GELU(), nn.Dropout(.1), nn.Linear(384, 3))

    def forward(self, x):
        return self.net(x)


def _softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def _current_features(bundle):
    q = np.asarray(bundle["x"][:, 15, :], dtype=np.float32)
    if np.any(q[:, 2:5] != 0):
        raise ValueError("baseline current target result is not masked")
    return q[:, [0, 1, 5, 6]]


def _baseline_probability(model_id, bundle, device):
    cur = _current_features(bundle)
    side = bundle["side"]
    own_to_white = lambda p: np.where((side == 1)[:, None], np.asarray(p)[:, ::-1], p)
    if model_id in ("B1", "B2"):
        cfg = json.loads((BASELINE_CONFIGS / f"{model_id}.json").read_text())["parameters"]
        dwhite = cur[:, 0].astype(np.float64) * np.where(side == 0, 1., -1.)
        u = float(cfg["a"]) * dwhite / 400.
        v = np.full(len(dwhite), float(cfg["b"]), dtype=np.float64)
        for name, item in cfg.get("extra", {}).items():
            column = {"mean": 1, "base": 2, "inc": 3}[name]
            v += float(item["weight"]) * (cur[:, column] - float(item["mu"])) / float(item["sd"])
        return _softmax(np.column_stack((u, v, -u)))
    if model_id == "B4":
        from joblib import load
        model = load(BASELINE_RUNS / "B4/model.joblib")
        p = model.predict_proba(cur)
        return own_to_white(_order_probability(model.classes_, p))
    if model_id == "B5":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier()
        model.load_model(str(BASELINE_RUNS / "B5/model.cbm"), format="cbm")
        p = model.predict_proba(cur, thread_count=8, verbose=False)
        return own_to_white(_order_probability(model.classes_, p))
    if model_id == "B6":
        import xgboost as xgb
        meta = json.loads((BASELINE_RUNS / "B6/meta.json").read_text())
        model = xgb.Booster()
        model.load_model(str(BASELINE_RUNS / "B6/model.ubj"))
        model.set_param({"device": "cpu"})
        p = model.predict(xgb.DMatrix(cur), iteration_range=(0, int(meta["best_iteration"]) + 1))
        return own_to_white(_order_probability(np.arange(3), p))
    if model_id == "B7":
        meta = json.loads((BASELINE_RUNS / "B7/meta.json").read_text())
        scaler = meta["scaler"]
        mu = np.asarray(scaler["mu"], dtype=np.float32)
        sd = np.asarray(scaler["sd"], dtype=np.float32)
        ckpt = torch.load(BASELINE_RUNS / "B7/model.pt", map_location="cpu", weights_only=True)
        model = _B7MLP().to(device)
        model.load_state_dict(ckpt["model"], strict=True)
        model.eval()
        chunks = []
        with torch.no_grad():
            for start in range(0, len(cur), 4096):
                z = (cur[start:start + 4096] - mu) / sd
                chunks.append(torch.softmax(model(torch.from_numpy(z).to(device)), dim=1)
                              .cpu().double().numpy())
        return own_to_white(np.concatenate(chunks))
    raise ValueError("unknown baseline: " + model_id)


def _order_probability(classes, p):
    classes = np.asarray(classes)
    if set(map(int, classes.tolist())) != {0, 1, 2}:
        raise ValueError("baseline class order is not W/D/L IDs 0/1/2")
    order = [int(np.flatnonzero(classes == k)[0]) for k in range(3)]
    result = np.asarray(p, dtype=np.float64)[:, order]
    _check_prob(result, "baseline")
    return result


def _confusion(y, pred, weight):
    cm = np.bincount(3 * y + pred, weights=weight, minlength=9).reshape(3, 3)
    denom = cm.sum(0) + cm.sum(1)
    f1 = np.divide(2 * np.diag(cm), denom, out=np.zeros(3), where=denom > 0)
    draw = cm[1].sum()
    return float(f1.mean()), (float(cm[1, 1] / draw) if draw else math.nan)


def _weighted_by_game(frame, values):
    tmp = pd.DataFrame({"g": frame.g.to_numpy(), "value": np.asarray(values, dtype=np.float64)})
    return float(tmp.groupby("g").value.mean().mean())


def _prob_metrics(frame, p):
    _check_prob(p, "scoring")
    y = frame.y_white.to_numpy(dtype=np.int64)
    pred = p.argmax(1)
    nll = -np.log(p[np.arange(len(y)), y].clip(1e-15, 1))
    brier = np.square(p - np.eye(3)[y]).sum(1)
    actual_score = 1. - y * .5
    predicted_score = p[:, 0] + .5 * p[:, 1]
    tv = np.full(len(frame), np.nan, dtype=np.float64)
    f = pd.DataFrame({"g": frame.g.to_numpy(), "pW": p[:, 0], "pD": p[:, 1], "pL": p[:, 2]})
    for _, ix in f.groupby("g").indices.items():
        if len(ix) == 2:
            tv[ix] = .5 * np.abs(p[ix[0]] - p[ix[1]]).sum()
    dual_tv = tv[np.isfinite(tv)]
    return {"log_loss": _weighted_by_game(frame, nll), "brier": _weighted_by_game(frame, brier),
        "accuracy": _weighted_by_game(frame, (pred == y).astype(float)),
        "macro_f1": _confusion(y, pred, 1 / frame.groupby("g").g.transform("size").to_numpy())[0],
        "draw_recall": _confusion(y, pred, 1 / frame.groupby("g").g.transform("size").to_numpy())[1],
        "mean_tv": float(np.mean(dual_tv)) if len(dual_tv) else math.nan,
        "score_mse": _weighted_by_game(frame, (predicted_score - actual_score) ** 2)}


def _rule_metrics(frame, bundle, model_id):
    cur = _current_features(bundle)
    d_white = cur[:, 0].astype(np.float64) * np.where(bundle["side"] == 0, 1., -1.)
    y = frame.y_white.to_numpy(dtype=np.int64)
    if model_id == "B0a":
        pred = higher_rated_side(d_white).astype(np.int64)
        weight = 1 / frame.groupby("g").g.transform("size").to_numpy()
        macro, draw = _confusion(y, pred, weight)
        return {"log_loss": math.nan, "brier": math.nan,
            "accuracy": _weighted_by_game(frame, (pred == y).astype(float)),
            "macro_f1": macro, "draw_recall": draw, "mean_tv": math.nan,
            "score_mse": math.nan}, pred
    expected = elo400_expected_score(d_white)
    mse = _weighted_by_game(frame, (expected - (1 - y * .5)) ** 2)
    return {"log_loss": math.nan, "brier": math.nan, "accuracy": math.nan,
        "macro_f1": math.nan, "draw_recall": math.nan, "mean_tv": math.nan,
        "score_mse": mse}, expected


def _write_predictions(out, model_id, frame, p):
    path = out / "predictions" / f"{model_id}.parquet"
    saved = frame[["g", "side", "eid", "t", "y_white"]].copy()
    saved[list(PROBS)] = p
    saved.to_parquet(path, index=False)
    return path


def _align_precomputed(path, frame):
    saved = pd.read_parquet(path)
    if len(saved) != len(frame) or saved.duplicated(["g", "side"]).any():
        raise ValueError(f"{path}: precomputed prediction keys/count are invalid")
    saved = saved.set_index(["g", "side"]).reindex(
        pd.MultiIndex.from_frame(frame[["g", "side"]]))
    for column in ("eid", "t"):
        if column not in saved or not np.array_equal(saved[column].to_numpy(), frame[column].to_numpy()):
            raise ValueError(f"{path}: precomputed {column} differs from final target package")
    p = saved[list(PROBS)].to_numpy(dtype=np.float64)
    _check_prob(p, path)
    return p


def precompute(device="cpu", threads=4):
    """Generate label-free prediction caches for finished checkpoints."""
    torch.set_num_threads(max(1, int(threads)))
    bundles = {
        "2025_titled_only": _features_from_bin(TT25_INPUT),
        "2026_titled_tuesday": _features_2026(TT26_INPUT),
        "2025_regular_3p0": _features_from_bin(REGULAR_INPUT),
    }
    expected_counts = {"2025_titled_only": (7204, 8462, 1258),
        "2026_titled_tuesday": (94352, 173524, 79172),
        "2025_regular_3p0": (10000, 10000, 0)}
    expected_events = {"2025_titled_only": 9, "2026_titled_tuesday": 49}
    for cohort, bundle in bundles.items():
        _, inverse, count = np.unique(bundle["games"], return_inverse=True, return_counts=True)
        actual = (int(np.unique(bundle["games"]).size), len(bundle["games"]), int((count == 2).sum()))
        if actual != expected_counts[cohort]:
            raise ValueError(f"{cohort}: feature-only precompute denominator mismatch {actual}")
        if cohort in expected_events and int(np.unique(bundle["events"]).size) != expected_events[cohort]:
            raise ValueError(f"{cohort}: feature-only precompute event count mismatch")
    root = RUNS / "precomputed"
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort, bundle in bundles.items():
        target = root / cohort
        target.mkdir(parents=True, exist_ok=True)
        for model_id in AR3_IDS:
            complete = RUNS / model_id / "training_complete.json"
            if not complete.is_file():
                continue
            done = json.loads(complete.read_text())
            if done.get("status") != "complete":
                continue
            checkpoint = RUNS / model_id / "model.pt"
            path = target / f"{model_id}.parquet"
            if path.is_file():
                saved = pd.read_parquet(path)
                if (len(saved) == len(bundle["games"])
                    and np.array_equal(saved.g.to_numpy(), bundle["games"])
                    and np.array_equal(saved.side.to_numpy(), bundle["side"])
                    and np.array_equal(saved.eid.to_numpy(), bundle["events"])
                    and np.array_equal(saved.t.to_numpy(), bundle["times"])):
                    _check_prob(saved[list(PROBS)].to_numpy(dtype=np.float64), path)
                    rows.append({"cohort": cohort, "model_id": model_id,
                        "prediction_path": _repo_path(path), "status": "reused_cache",
                        "views": len(saved), "checkpoint_sha256": sha256(checkpoint)})
                    continue
                raise ValueError(f"refusing to replace misaligned precompute cache: {path}")
            p = _predict_ar3(model_id, bundle, device)
            frame = pd.DataFrame({"g": bundle["games"], "side": bundle["side"],
                "eid": bundle["events"], "t": bundle["times"]})
            frame[list(PROBS)] = p
            frame.to_parquet(path, index=False)
            rows.append({"cohort": cohort, "model_id": model_id,
                "prediction_path": _repo_path(path), "status": "predicted_without_labels",
                "views": len(frame), "checkpoint_sha256": sha256(checkpoint)})
            print("PRECOMPUTED", cohort, model_id, "views", len(frame), "labels_not_loaded", flush=True)
    manifest = {"purpose": "label-free prediction cache; no metrics or checkpoint selection",
        "device": device, "threads": max(1, int(threads)), "datasets": {
            name: {"source_path": _repo_path(bundle["source_path"]),
                "source_sha256": _safe_sha(bundle["source_path"]),
                "partial_snapshot": bundle.get("partial", False),
                "views": len(bundle["games"])} for name, bundle in bundles.items()},
        "models_cached": {name: sorted(r["model_id"] for r in rows if r["cohort"] == name)
            for name in bundles}, "files": rows}
    (root / "precompute_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("PRECOMPUTE_COMPLETE", {name: len(manifest["models_cached"][name]) for name in bundles}, flush=True)


def _atomic_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            clean = {key: ("—" if isinstance(value, (float, np.floating)) and not np.isfinite(value)
                else value) for key, value in row.items()}
            writer.writerow(clean)


def _make_output_root():
    base = REPORTS
    if not base.exists() or not any(base.iterdir()):
        return base
    n = 2
    while (ROOT / f"reports/ar3_seed42_v{n}").exists():
        n += 1
    return ROOT / f"reports/ar3_seed42_v{n}"


def _verify_all_checkpoints():
    missing = []
    normalization = json.loads((RUNS / "normalization.json").read_text())
    for model_id in AR3_IDS:
        out = RUNS / model_id
        if not all((out / f).is_file() for f in ("model.pt", "meta.json", "training_complete.json")):
            missing.append(model_id)
            continue
        meta = json.loads((out / "meta.json").read_text())
        done = json.loads((out / "training_complete.json").read_text())
        config_path,model_config=load_model_config(model_id)
        config_hash=sha256(config_path)
        series=model_config["series"]
        h=int(model_config["history_length"])
        mode=model_config["weight_mode"]
        expected=model_config["data"]
        architecture=model_config["architecture"]
        games_views = (7724, 8993) if series == "M" else (127, 187)
        selection = json.loads((out / "selection_scores/summary.json").read_text()) \
            if (out / "selection_scores/summary.json").is_file() else {}
        matches = (meta.get("model_id") == model_id and meta.get("series") == series
            and meta.get("history_length") == h and meta.get("weight_mode") == mode
            and meta.get("seed") == 42 and meta.get("params") == architecture["parameters"]
            and meta.get("config_sha256") == config_hash
            and normalization.get("config_sha256_by_model",{}).get(model_id) == config_hash
            and done.get("status") == "complete" and done.get("model_id") == model_id
            and done.get("config_sha256") == config_hash
            and (done.get("games"), done.get("views")) == games_views
            and (selection.get("games"), selection.get("views")) == games_views)
        if not matches:
            missing.append(model_id)
    if missing:
        raise RuntimeError("AR3 checkpoints are incomplete: " + ", ".join(missing))


def _old_baselines(bundle, frame, model_ids, cohort, out, device):
    predicted = {}
    if cohort == "2025_titled_only":
        source_dir = TT25_BASELINES
        for model_id in model_ids:
            predicted[model_id] = _aligned_prob(source_dir / f"{model_id}.parquet", frame)
    elif cohort == "2025_regular_3p0":
        for model_id in model_ids:
            predicted[model_id] = _aligned_prob(REGULAR_BASELINES / f"{model_id}.parquet", frame)
    elif cohort == "2026_titled_tuesday":
        for model_id in model_ids:
            predicted[model_id] = _baseline_probability(model_id, bundle, device)
    else:
        raise ValueError(cohort)
    return predicted


def _registry_rows(out_root, ids_by_cohort):
    rows = []
    def prediction_path(cohort, model_id):
        if model_id not in ids_by_cohort.get(cohort, ()):
            return ""
        suffix = "_rule_views.csv" if model_id in ("B0a", "B0b") else ".parquet"
        filename = model_id + suffix if suffix == ".parquet" else model_id + suffix
        if cohort == "2026_titled_tuesday":
            directory = "2026_titled_tuesday"
        elif cohort == "2025_regular_3p0":
            directory = "2025_regular_3p0"
        else:
            directory = "2025_titled_only"
        return _repo_path(out_root / directory / (filename if suffix == "_rule_views.csv"
            else "predictions/" + filename))
    for model_id in ("B0a", "B0b", "B1", "B2", "B4", "B5", "B6", "B7", *AR3_IDS):
        is_ar3 = model_id in AR3_IDS
        meta_path = RUNS / model_id / "meta.json" if is_ar3 else BASELINE_RUNS / model_id / "meta.json"
        if model_id in ("B1", "B2"):
            meta_path = BASELINE_CONFIGS / f"{model_id}.json"
        meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        ar3_config_path=load_model_config(model_id)[0] if is_ar3 else None
        baseline_config_path=(ROOT/"train_baseline/configs"/f"{model_id}.json") if model_id in ("B4","B5","B6","B7") else meta_path if model_id in ("B1","B2") else None
        checkpoint = RUNS / model_id / "model.pt" if is_ar3 else {
            "B0a": "", "B0b": "", "B1": "", "B2": "", "B4": BASELINE_RUNS / "B4/model.joblib",
            "B5": BASELINE_RUNS / "B5/model.cbm", "B6": BASELINE_RUNS / "B6/model.ubj",
            "B7": BASELINE_RUNS / "B7/model.pt"}.get(model_id, "")
        legacy_alias = (f"{'T' if model_id.startswith('M') else 'P'}{model_id[1:]}" if is_ar3 else "")
        rows.append({"model_id": model_id, "legacy_alias": legacy_alias,
            "family": model_id[0] if is_ar3 else "B-baseline",
            "history_length": meta.get("history_length", ""), "weight_mode": meta.get("weight_mode", ""),
            "checkpoint_path": _repo_path(checkpoint), "config_path": _repo_path(ar3_config_path) if is_ar3 else
                (_repo_path(baseline_config_path) if baseline_config_path and baseline_config_path.is_file()
                 else (_repo_path(meta_path) if meta_path.is_file() else "")),
            "run_config_snapshot_path": _repo_path(RUNS / model_id / "config.json") if is_ar3 else
                (_repo_path(meta_path) if meta_path.is_file() else ""),
            "checkpoint_sha256": _safe_sha(checkpoint) if checkpoint else "",
            "source_code_sha256": meta.get("code_sha256", ""),
            "selection_best_step": meta.get("best_step", ""),
            "selection_log_loss": meta.get("best_validation_log_loss", ""),
            "physical_gpu_uuid": meta.get("physical_gpu_uuid", ""),
            "effective_batch_size": meta.get("effective_batch_size", meta.get("batch", "")),
            "micro_batch": meta.get("micro_batch", ""),
            "gradient_accumulation": meta.get("gradient_accumulation", ""),
            "batch_probe_performed": meta.get("batch_probe_performed", ""),
            "oom_retries": meta.get("oom_retries", ""),
            "prediction_path_2025_titled_only": prediction_path("2025_titled_only", model_id),
            "prediction_path_2026_titled_tuesday": prediction_path("2026_titled_tuesday", model_id),
            "prediction_path_2025_regular_3p0": prediction_path("2025_regular_3p0", model_id)})
    return rows


def _history_gain(rows, out):
    by_id = {r["model_id"]: r for r in rows}
    result = []
    for series in "MN":
        for mode in "ULEC":
            base = by_id[f"{series}0{mode}"]["log_loss"]
            result.append({"series": series, "weight_mode": mode,
                "ll_h0": base,
                "ll_h5": by_id[f"{series}5{mode}"]["log_loss"],
                "ll_h10": by_id[f"{series}10{mode}"]["log_loss"],
                "ll_h15": by_id[f"{series}15{mode}"]["log_loss"],
                "gain_h5": base - by_id[f"{series}5{mode}"]["log_loss"],
                "gain_h10": base - by_id[f"{series}10{mode}"]["log_loss"],
                "gain_h15": base - by_id[f"{series}15{mode}"]["log_loss"]})
    _atomic_csv(out / "history_gain.csv", result, list(result[0]))


def _legacy_comparison_2025(out, frame, new_rows):
    old_dir = TT25_BASELINES
    available = all((old_dir / f"{m}.parquet").is_file() for m in
        (f"{s}{h}{w}" for s in "PT" for h in (15, 10, 5, 0) for w in "ULEC"))
    if not available:
        return []
    new_by_id = {r["model_id"]: r for r in new_rows}
    rows = []
    for old_series, new_series in (("T", "M"), ("P", "N")):
        for history in (15, 10, 5, 0):
            for mode in "ULEC":
                old_id = f"{old_series}{history}{mode}"
                new_id = f"{new_series}{history}{mode}"
                p = _aligned_prob(old_dir / f"{old_id}.parquet", frame)
                old_metric = _prob_metrics(frame, p)
                new_metric = new_by_id[new_id]
                rows.append({"legacy_id": old_id, "ar3_id": new_id,
                    "games": int(frame.g.nunique()), "views": len(frame),
                    "legacy_log_loss": old_metric["log_loss"], "ar3_log_loss": new_metric["log_loss"],
                    "delta_ar3_minus_legacy": new_metric["log_loss"] - old_metric["log_loss"],
                    "legacy_brier": old_metric["brier"], "ar3_brier": new_metric["brier"]})
    _atomic_csv(out / "legacy_comparison.csv", rows, list(rows[0]))
    return rows


def _regular_rating_bands(out, bundle, frame, probabilities, b0a_predictions):
    records = bundle["records"]
    rating = records["r"].astype(np.int64)
    abs_gap = np.abs(records["x"][:, 15, 0].astype(np.float64))
    rows = []
    covered = np.zeros(len(rating), dtype=bool)
    for lower in range(1100, 3100, 200):
        upper = lower + 200
        mask = (rating >= lower) & (rating < upper)
        covered |= mask
        if not mask.any():
            raise ValueError(f"regular 3+0 rating band {lower}-{upper} has no games")
        sub = frame.loc[mask].reset_index(drop=True)
        players = int(np.unique(records["pid"][mask]).size)
        mean_gap = float(abs_gap[mask].mean())
        y = sub.y_white.to_numpy(dtype=np.int64)
        b0a_pred = np.asarray(b0a_predictions)[mask]
        weight = 1 / sub.groupby("g").g.transform("size").to_numpy()
        b0a_accuracy = _weighted_by_game(sub, b0a_pred == y)
        for model_id, p in probabilities.items():
            metric = _prob_metrics(sub, p[mask])
            rows.append({"band": f"{lower}-{upper}", "rating_lower_inclusive": lower,
                "rating_upper_exclusive": upper, "accounts": players, "games": len(sub),
                "mean_abs_rating_gap": mean_gap, "model_id": model_id, **metric,
                "accuracy_vs_B0a_percentage_points": 100 * (metric["accuracy"] - b0a_accuracy)})
        macro, draw = _confusion(y, b0a_pred, weight)
        rows.append({"band": f"{lower}-{upper}", "rating_lower_inclusive": lower,
            "rating_upper_exclusive": upper, "accounts": players, "games": len(sub),
            "mean_abs_rating_gap": mean_gap, "model_id": "B0a", "log_loss": math.nan,
            "brier": math.nan, "accuracy": _weighted_by_game(sub, b0a_pred == y),
            "macro_f1": macro, "draw_recall": draw, "mean_tv": math.nan, "score_mse": math.nan,
            "accuracy_vs_B0a_percentage_points": 0.0})
    if not covered.all() or sum(row["games"] for row in rows if row["model_id"] == "B0a") != len(frame):
        raise ValueError("ten rating bands do not cover all regular 3+0 target games")
    fields = ["band", "rating_lower_inclusive", "rating_upper_exclusive", "accounts", "games",
        "mean_abs_rating_gap", "model_id", "log_loss", "brier", "accuracy", "accuracy_vs_B0a_percentage_points",
        "macro_f1", "draw_recall", "mean_tv", "score_mse"]
    _atomic_csv(out / "rating_band_metrics.csv", rows, fields)


def _score_cohort(cohort, bundle, expected, baseline_ids, include_b0b, output_root, device):
    frame = _check_count(bundle, expected, cohort)
    expected_events = {"2025_titled_only": 9, "2026_titled_tuesday": 49}.get(cohort)
    event_count = int(frame.eid.nunique())
    if expected_events is not None and event_count != expected_events:
        raise ValueError(f"{cohort}: expected {expected_events} events, got {event_count}")
    out = output_root / cohort
    out.mkdir(parents=True, exist_ok=False)
    (out / "predictions").mkdir()
    prediction = _old_baselines(bundle, frame, baseline_ids, cohort, out, device)
    pre_manifest_path = RUNS / "precomputed/precompute_manifest.json"
    pre_manifest = json.loads(pre_manifest_path.read_text()) if pre_manifest_path.is_file() else {}
    pre_index = {(row["cohort"], row["model_id"]): row for row in pre_manifest.get("files", [])}
    rows = []
    all_probabilities = {}
    for model_id, p in prediction.items():
        _write_predictions(out, model_id, frame, p)
        all_probabilities[model_id] = p
        rows.append({"model_id": model_id, **_prob_metrics(frame, p)})

    for model_id in AR3_IDS:
        cache = RUNS / "precomputed" / cohort / f"{model_id}.parquet"
        entry = pre_index.get((cohort, model_id))
        if cache.is_file() and entry:
            if entry.get("checkpoint_sha256") != sha256(RUNS / model_id / "model.pt"):
                raise ValueError(f"{model_id}: precomputed probabilities use a different checkpoint")
            p = _align_precomputed(cache, frame)
        else:
            p = _predict_ar3(model_id, bundle, device)
        if len(p) != len(frame):
            raise ValueError(f"{model_id}: prediction rows do not match target views")
        _write_predictions(out, model_id, frame, p)
        all_probabilities[model_id] = p
        rows.append({"model_id": model_id, **_prob_metrics(frame, p)})

    rule_ids = ["B0a"] + (["B0b"] if include_b0b else [])
    rule_rows = []
    for model_id in rule_ids:
        metrics, value = _rule_metrics(frame, bundle, model_id)
        rule_rows.append({"model_id": model_id, **metrics})
        col = "predicted_wdl" if model_id == "B0a" else "expected_white_score"
        rule_frame = frame.copy()
        rule_frame[col] = value
        rule_frame.to_csv(out / f"{model_id}_rule_views.csv", index=False)
        if model_id == "B0a": b0a_predictions = np.asarray(value)
    if cohort == "2025_regular_3p0":
        _regular_rating_bands(out, bundle, frame, all_probabilities, b0a_predictions)
    rows.extend(rule_rows)

    probability_rows = [r for r in rows if r["model_id"] != "B0a" and r["model_id"] != "B0b"]
    expected_models = 35 if cohort == "2025_regular_3p0" else 40
    expected_probabilities = 34 if cohort == "2025_regular_3p0" else 38
    if len(rows) != expected_models or len({r["model_id"] for r in rows}) != expected_models:
        raise ValueError(f"{cohort}: expected {expected_models} unique model rows")
    if len(probability_rows) != expected_probabilities:
        raise ValueError(f"{cohort}: expected {expected_probabilities} probability models")
    probability_rows.sort(key=lambda r: (r["log_loss"], r["brier"], r["model_id"]))
    for rank, row in enumerate(probability_rows, 1):
        row["rank"] = rank
    final = probability_rows + [{**r, "rank": "—"} for r in rule_rows]
    order = ["rank", "model_id", "log_loss", "brier", "accuracy", "macro_f1",
        "draw_recall", "mean_tv", "score_mse"]
    _atomic_csv(out / "leaderboard.csv", final, order)
    _history_gain(rows, out)
    legacy = _legacy_comparison_2025(out, frame, rows) if cohort == "2025_titled_only" else []

    summary = [f"# AR3 seed 42 · {cohort}", "",
        f"Events: {event_count:,}; games: {frame.g.nunique():,}; views: {len(frame):,}; dual-view games: {expected[2]:,}.",
        "Every model uses this exact `(g, side)` key set, white-oriented labels, and one equal total weight per game.",
        "Checkpoint selection used only the series-specific original development validation package.",
        "The existing training packages retain `mixed_rating_proxy_v1`; its opponent post-game rating can be label-related. Evaluation uses the frozen cohort ratings as packaged.",
        "The legacy-vs-AR3 comparison changes the time-control inputs, token encoding, and attention structure together; its differences cannot be attributed to any one change.", "",
        "| Rank | Model | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw Recall ↑ | Mean TV | Score MSE ↓ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    if cohort == "2025_regular_3p0":
        summary.insert(4, "`rating_band_metrics.csv` reports the original ten 200-point rating bands from 1100 to 3100.")
    if cohort == "2026_titled_tuesday" and bundle.get("partial"):
        summary.insert(4, "This score is for the requested frozen 49-event snapshot; its dataset manifest marks the snapshot partial, so it is not a final full-year coverage claim.")
    def fmt(x, percent=False):
        if x is None or not np.isfinite(x): return "—"
        return f"{x*100:.2f}%" if percent else f"{x:.6f}"
    for row in final:
        summary.append("| " + " | ".join((str(row["rank"]), row["model_id"],
            fmt(row["log_loss"]), fmt(row["brier"]), fmt(row["accuracy"], True),
            fmt(row["macro_f1"], True), fmt(row["draw_recall"], True),
            fmt(row["mean_tv"]), fmt(row["score_mse"]))) + " |")
    if legacy:
        summary.extend(["", "The 32 old T/P predictions were compared only after exact target-key alignment; see `legacy_comparison.csv`."])
    (out / "leaderboard.md").write_text("\n".join(summary) + "\n")
    source = {"cohort": cohort, "events": event_count, "games": int(frame.g.nunique()), "views": int(len(frame)),
        "dual_view_games": int(expected[2]), "source_path": _repo_path(bundle["source_path"]),
        "source_sha256": _safe_sha(bundle["source_path"]) if bundle.get("source_path") else None,
        "models": len(rows), "ar3_models": len(AR3_IDS), "baseline_models": len(baseline_ids),
        "training_rating_policy": "mixed_rating_proxy_v1",
        "evaluation_rating_policy": "lagged_both_v1",
        "selection_data_used_for_checkpoint_choice": "original series validation only",
        "device": device}
    if cohort == "2026_titled_tuesday":
        source.update({"dataset_manifest_sha256": _safe_sha(TT26_INPUT / "dataset_manifest.json"),
            "partial_snapshot": bundle["partial"],
            "test_target_games": bundle["test_target_games"], "zero_view_games": bundle["zero_view_games"]})
    if cohort == "2025_regular_3p0" and bundle.get("records") is not None:
        source["accounts"] = int(np.unique(bundle["records"]["pid"]).size)
    (out / "run.json").write_text(json.dumps(source, indent=2, default=str) + "\n")
    (out / "COMPLETE").write_text("Complete: every requested model scored on the frozen cohort.\n")
    return rows, legacy


def build_all(device="cpu"):
    torch.set_num_threads(1)
    _verify_all_checkpoints()
    out_root = _make_output_root()
    out_root.mkdir(parents=True, exist_ok=True)
    bundles = {}
    tt25 = _bundle_from_bin(TT25_INPUT)
    _check_count(tt25, EXPECTED_TT25, "2025 official Titled Tuesday")
    if not TT25_BASELINES.is_dir():
        raise FileNotFoundError(TT25_BASELINES)
    bundles["2025_titled_only"] = (tt25, EXPECTED_TT25, BASELINE_PROB_IDS, True)

    from evaluation.tt2026_data import load_bundle
    # The requested cohort is the frozen 49-event test snapshot. If the source
    # manifest marks that snapshot partial, keep its explicit status in reports.
    tt26 = load_bundle(TT26_INPUT, allow_partial=True, verify_files=True)
    tt26["source_path"] = TT26_INPUT / "samples/test.bin"
    _check_count(tt26, EXPECTED_TT26, "2026 Titled Tuesday test split")
    bundles["2026_titled_tuesday"] = (tt26, EXPECTED_TT26, BASELINE_PROB_IDS, True)

    regular = _bundle_from_bin(REGULAR_INPUT)
    _check_count(regular, EXPECTED_REGULAR, "2025 regular Blitz 3+0")
    if int(np.unique(regular["records"]["pid"]).size) != 500:
        raise ValueError("2025 regular 3+0 sample does not contain 500 accounts")
    bundles["2025_regular_3p0"] = (regular, EXPECTED_REGULAR, ("B2", "B6"), False)

    ids_by_cohort = {}
    summaries = []
    for cohort, (bundle, expected, baseline_ids, has_b0b) in bundles.items():
        rows, legacy = _score_cohort(cohort, bundle, expected, baseline_ids, has_b0b, out_root, device)
        ids_by_cohort[cohort] = tuple(r["model_id"] for r in rows)
        best = min((r for r in rows if r["model_id"] not in ("B0a", "B0b")),
            key=lambda r: (r["log_loss"], r["brier"], r["model_id"]))
        summaries.append({"cohort": cohort, "models_scored": len(rows),
            "games": expected[0], "views": expected[1], "dual_view_games": expected[2],
            "events": int(np.unique(bundle["events"]).size) if cohort != "2025_regular_3p0" else "—",
            "top_probability_model": best["model_id"], "top_log_loss": best["log_loss"]})
    registry = _registry_rows(out_root, ids_by_cohort)
    _atomic_csv(out_root / "model_registry.csv", registry, list(registry[0]))
    partial_note = ""
    if tt26.get("partial"):
        partial_note = "\n\nThe 2026 file is the requested 49-event snapshot and its source manifest marks it partial. The leaderboard covers only its `test` split, not `seen` or `review`."
    (out_root / "summary.md").write_text("# AR3 seed 42 · three-cohort evaluation\n\n" +
        "The 2025 official Titled Tuesday, 2026 Titled Tuesday test split, and 2025 regular Blitz 3+0 were evaluated separately. The 2026 score was not used for checkpoint selection.\n\n" +
        "| Cohort | Events | Models | Games | Views | Dual-view games | Best probability model | Log Loss |\n|---|---:|---:|---:|---:|---:|---|---:|\n" +
        "\n".join(f"| {r['cohort']} | {r['events']} | {r['models_scored']} | {r['games']:,} | {r['views']:,} | {r['dual_view_games']:,} | {r['top_probability_model']} | {r['top_log_loss']:.6f} |" for r in summaries) +
        "\n\nEach cohort directory contains `leaderboard.csv`, `leaderboard.md`, `history_gain.csv`, per-view probability files, and `run.json`. The regular Blitz directory also has the ten rating-band table. The official 2025 Titled Tuesday directory has `legacy_comparison.csv` for old T/P checkpoints on identical keys." + partial_note + "\n")
    (out_root / "COMPLETE").write_text("Complete: all three requested cohorts passed their exact sample-count checks.\n")
    print("AR3_EVALUATION_COMPLETE", out_root, flush=True)
    return out_root


def self_test():
    frame = pd.DataFrame({"g": [1, 1, 2], "side": [0, 1, 0],
        "eid": [9, 9, 9], "t": [100, 100, 200], "y_white": [0, 0, 1]})
    p = np.asarray([[.7, .2, .1], [.2, .2, .6], [.2, .6, .2]], dtype=np.float64)
    metrics = _prob_metrics(frame, p)
    if not math.isfinite(metrics["log_loss"]) or not 0 <= metrics["mean_tv"] <= 1:
        raise AssertionError("metric aggregation failed")
    if metrics["mean_tv"] != .5 * np.abs(p[0] - p[1]).sum():
        raise AssertionError("dual-view TV aggregation failed")
    ordered = _order_probability(np.asarray([2, 0, 1]), np.asarray([[.1, .7, .2]]))
    if not np.allclose(ordered, [[.7, .2, .1]]):
        raise AssertionError("W/D/L class ordering failed")
    try:
        _check_count({"x": np.zeros((3, 16, 7)), "games": frame.g.to_numpy(),
            "side": frame.side.to_numpy(), "events": frame.eid.to_numpy(),
            "times": frame.t.to_numpy(), "y_white": frame.y_white.to_numpy()}, (3, 3, 1), "self-test")
    except ValueError as exc:
        if "expected" not in str(exc): raise
    else:
        raise AssertionError("incorrect count check did not fail")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        z = np.zeros(10, dtype=ROW)
        z["g"] = np.arange(1, 11)
        z["pid"] = np.arange(101, 111)
        z["r"] = np.arange(1100, 3100, 200)
        z["x"][:, 15, 0] = np.linspace(-50, 50, 10)
        z["x"][:, 15, 1] = z["r"] - z["x"][:, 15, 0] / 2
        band_frame = pd.DataFrame({"g": z["g"], "side": z["side"], "eid": z["eid"],
            "t": z["t"], "y_white": z["y"]})
        test_p = np.tile(np.asarray([[.5, .2, .3]]), (10, 1))
        _regular_rating_bands(Path(tmp), {"records": z}, band_frame,
            {"B2": test_p}, np.zeros(10, dtype=np.int64))
        band_table = pd.read_csv(Path(tmp) / "rating_band_metrics.csv")
        if band_table.band.nunique() != 10 or len(band_table) != 20:
            raise AssertionError("rating-band report did not preserve all ten bands")
    print("PASS: cohort keys, W/D/L order, game-equal metrics and dual-view TV", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("self-test", "precompute", "run"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.command == "self-test": self_test()
    elif args.command == "precompute": precompute(args.device, args.threads)
    else: build_all(args.device)


if __name__ == "__main__":
    main()
