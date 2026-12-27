#!/usr/bin/env python3
"""Compare white- and black-player predictions for the same 2026 games."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
BANDS = ["0-500", "500-1000", "1000-1500", "1500-2000", "2000-2500", "2500-3000"]
MODELS = [
    "G0-500", "G500-1000", "G1000-1500", "G1500-2000", "G2000-2500", "G2500-3000",
    "GallU", "Gall1U", "Gall2U", "Gall3U", "Gall4U", "Gall10U", "Gall5U", "Gall0U", "GallL", "GallE", "GallC",
]
G_ROOT = ROOT / "runs/g_series_2026_test_seed42/results"
GALL_ROOT = ROOT / "runs/gall_2026_test_seed42/results"
OUT = ROOT / "reports/paired_view_consistency_2026_seed42"


def result_root(model_id: str) -> Path:
    return GALL_ROOT if model_id.startswith("Gall") else G_ROOT


def log_loss(y: int, p: tuple[float, float, float]) -> float:
    return -math.log(max(min(p[y], 1.0), 1e-15))


def read_model_views(model_id: str) -> dict[int, dict[int, tuple[str, int, tuple[float, float, float]]]]:
    by_game: dict[int, dict[int, tuple[str, int, tuple[float, float, float]]]] = {}
    for band in BANDS:
        path = result_root(model_id) / model_id / band.replace("-", "_") / "predictions.csv"
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ["g", "side", "t", "y", "pW", "pD", "pL"]:
                raise ValueError(f"Unexpected prediction schema: {path}")
            count = 0
            for row in reader:
                game = int(row["g"])
                side = int(row["side"])
                y = int(row["y"])
                probs = (float(row["pW"]), float(row["pD"]), float(row["pL"]))
                if side not in (0, 1) or y not in (0, 1, 2):
                    raise ValueError(f"Invalid side/label in {path}: {side}, {y}")
                if not all(math.isfinite(p) and 0 <= p <= 1 for p in probs) or abs(sum(probs) - 1) > 1e-6:
                    raise ValueError(f"Invalid probability row in {path}: {probs}")
                y_white = y if side == 0 else 2 - y
                p_white = probs if side == 0 else (probs[2], probs[1], probs[0])
                sides = by_game.setdefault(game, {})
                if side in sides:
                    raise ValueError(f"Duplicate (game, side) across buckets: {model_id} {game} {side}")
                sides[side] = (band, y_white, p_white)
                count += 1
            if count != 150_000:
                raise ValueError(f"Wrong bucket denominator for {model_id} {band}: {count}")
    return by_game


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    band_pair_rows = []
    pair_path = OUT / "paired_game_differences.csv"
    pair_fields = [
        "model_id", "g", "white_band", "black_band", "y_white",
        "pW_white_view", "pD_white_view", "pL_white_view",
        "pW_black_as_white", "pD_black_view", "pL_black_as_white",
        "tv_distance", "abs_delta_pW", "abs_delta_pD", "abs_delta_pL",
        "class_agreement", "log_loss_white_view", "log_loss_black_view", "abs_log_loss_gap",
    ]
    first_signature = None
    with pair_path.open("w", newline="", encoding="utf-8") as pair_stream:
        pair_writer = csv.DictWriter(pair_stream, fieldnames=pair_fields)
        pair_writer.writeheader()
        for model_id in MODELS:
            views = read_model_views(model_id)
            tvs = []
            delta_w = []
            delta_d = []
            delta_l = []
            pred_agree = 0
            same_tvs = []
            cross_tvs = []
            by_band_pair = defaultdict(lambda: {
                "count": 0, "tv": 0.0, "delta_w": 0.0, "delta_d": 0.0, "delta_l": 0.0, "agree": 0
            })
            signature = set()
            for game, sides in views.items():
                if 0 not in sides or 1 not in sides:
                    continue
                white_band, y_white, p_white = sides[0]
                black_band, y_black, p_black = sides[1]
                if y_white != y_black:
                    raise ValueError(f"White/black labels disagree for {model_id} game {game}: {y_white}, {y_black}")
                deltas = tuple(abs(a - b) for a, b in zip(p_white, p_black))
                tv = 0.5 * sum(deltas)
                agree = int(max(range(3), key=p_white.__getitem__) == max(range(3), key=p_black.__getitem__))
                ll_white = log_loss(y_white, p_white)
                ll_black = log_loss(y_white, p_black)
                pair_writer.writerow({
                    "model_id": model_id, "g": game, "white_band": white_band, "black_band": black_band,
                    "y_white": y_white,
                    "pW_white_view": p_white[0], "pD_white_view": p_white[1], "pL_white_view": p_white[2],
                    "pW_black_as_white": p_black[0], "pD_black_view": p_black[1], "pL_black_as_white": p_black[2],
                    "tv_distance": tv, "abs_delta_pW": deltas[0], "abs_delta_pD": deltas[1], "abs_delta_pL": deltas[2],
                    "class_agreement": agree, "log_loss_white_view": ll_white,
                    "log_loss_black_view": ll_black, "abs_log_loss_gap": abs(ll_white - ll_black),
                })
                tvs.append(tv)
                delta_w.append(deltas[0])
                delta_d.append(deltas[1])
                delta_l.append(deltas[2])
                pred_agree += agree
                signature.add((game, white_band, black_band))
                if white_band == black_band:
                    same_tvs.append(tv)
                else:
                    cross_tvs.append(tv)
                bucket = by_band_pair[(white_band, black_band)]
                bucket["count"] += 1
                bucket["tv"] += tv
                bucket["delta_w"] += deltas[0]
                bucket["delta_d"] += deltas[1]
                bucket["delta_l"] += deltas[2]
                bucket["agree"] += agree
            if first_signature is None:
                first_signature = signature
            elif signature != first_signature:
                raise ValueError(f"Paired-game keys differ between models: {model_id}")
            if not tvs:
                raise ValueError(f"No paired games found for {model_id}")
            sorted_tv = sorted(tvs)
            p90 = sorted_tv[min(len(sorted_tv) - 1, int(0.90 * (len(sorted_tv) - 1)))]
            summary_rows.append({
                "model_id": model_id, "paired_games": len(tvs),
                "same_band_pairs": len(same_tvs), "cross_band_pairs": len(cross_tvs),
                "single_view_games": len(views) - len(tvs),
                "mean_tv": sum(tvs) / len(tvs), "median_tv": median(tvs),
                "p90_tv": p90, "max_tv": max(tvs),
                "mean_abs_delta_pW": sum(delta_w) / len(delta_w),
                "mean_abs_delta_pD": sum(delta_d) / len(delta_d),
                "mean_abs_delta_pL": sum(delta_l) / len(delta_l),
                "predicted_class_agreement": pred_agree / len(tvs),
                "mean_tv_same_band": sum(same_tvs) / len(same_tvs) if same_tvs else None,
                "mean_tv_cross_band": sum(cross_tvs) / len(cross_tvs) if cross_tvs else None,
            })
            for (white_band, black_band), value in sorted(by_band_pair.items()):
                band_pair_rows.append({
                    "model_id": model_id, "white_band": white_band, "black_band": black_band,
                    "paired_games": value["count"], "mean_tv": value["tv"] / value["count"],
                    "mean_abs_delta_pW": value["delta_w"] / value["count"],
                    "mean_abs_delta_pD": value["delta_d"] / value["count"],
                    "mean_abs_delta_pL": value["delta_l"] / value["count"],
                    "predicted_class_agreement": value["agree"] / value["count"],
                })
            print(model_id, "paired_games", len(tvs), "mean_tv", round(sum(tvs) / len(tvs), 6), flush=True)

    for name, rows in (("model_summary.csv", summary_rows), ("rating_band_pairs.csv", band_pair_rows)):
        with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        "# Paired-view prediction consistency — 2026 test snapshot",
        "",
        "For each game with both player views selected, the black player's W/D/L probabilities were reversed into White's perspective and compared with the white player's probabilities. Each matched game contributes one pair. All thirteen G/Gall models share the same matched-game keys.",
        "",
        "| Model | Paired games | Same-band pairs | Cross-band pairs | Mean TV | Median TV | P90 TV | Mean |Δ pD| | Class agreement | Same-band mean TV | Cross-band mean TV |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in summary_rows:
        same = "—" if r["mean_tv_same_band"] is None else f"{r['mean_tv_same_band']:.6f}"
        cross = "—" if r["mean_tv_cross_band"] is None else f"{r['mean_tv_cross_band']:.6f}"
        lines.append(f"| {r['model_id']} | {r['paired_games']:,} | {r['same_band_pairs']:,} | {r['cross_band_pairs']:,} | {r['mean_tv']:.6f} | {r['median_tv']:.6f} | {r['p90_tv']:.6f} | {r['mean_abs_delta_pD']:.6f} | {r['predicted_class_agreement']:.2%} | {same} | {cross} |")
    lines += [
        "",
        "TV is half the L1 distance between the two white-oriented probability vectors. A value of 0 means identical W/D/L probabilities; 1 is the maximum possible distance. The model summary CSV also includes mean absolute W/D/L probability gaps and the number of unpaired games. `paired_game_differences.csv` contains per-game probabilities and loss gaps. `rating_band_pairs.csv` breaks pairs down by the white and black focal-player rating buckets.",
        "",
        "This measures prediction consistency between the two available player-history views. It does not merge the predictions or replace the per-view test scores.",
    ]
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("REPORT", OUT, "PAIRS_PER_MODEL", len(first_signature or []), flush=True)


if __name__ == "__main__":
    main()
