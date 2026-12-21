#!/usr/bin/env python3
"""Build the static figures embedded in RESULTS.md from reviewed reports."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "assets" / "figures"
REPORTS = ROOT / "reports"
MN_REPORT = REPORTS / "ar3_seed42" / "mn_series_metrics.csv"
OLD_2025 = REPORTS / "leaderboard_2025_titled_only_seed42_v2" / "leaderboard.csv"
OLD_2026 = REPORTS / "test_2026_interim_seed42_round11_v2" / "leaderboard.csv"
REGULAR = REPORTS / "regular_3p0_10k_seed42" / "summary.md"
RATING_BANDS = REPORTS / "regular_3p0_10k_seed42" / "analysis" / "by_rating.csv"

COHORT_FILES = {
    "2025 TT": ("2025_titled_only", OLD_2025),
    "2026 TT": ("2026_titled_tuesday", OLD_2026),
    "Ordinary 3+0": ("2025_regular_3p0", None),
}
MN_COHORTS = {
    "2025 TT": "2025_titled_only",
    "2026 TT": "2026_titled_tuesday",
    "Ordinary 3+0": "2025_regular_3p0",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def read_regular_summary():
    lines = REGULAR.read_text(encoding="utf-8").splitlines()
    in_table = False
    rows = []
    for line in lines:
        if line.startswith("## 全量 10,000 局"):
            in_table = True
            continue
        if in_table and line.startswith("## "):
            break
        if not in_table or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if cells and cells[0] in ("模型", "---"):
            continue
        if cells and cells[0] and cells[0] != "—" and len(cells) >= 5:
            try:
                rows.append({"model_id": cells[0], "log_loss": float(cells[3]),
                             "brier": float(cells[4])})
            except ValueError:
                continue
    return rows


def load_cohort_scores():
    mn_rows = read_csv(MN_REPORT)
    scores = {}
    for label, (mn_cohort, old_path) in COHORT_FILES.items():
        rows = []
        if old_path is not None:
            rows.extend(read_csv(old_path))
        else:
            rows.extend(read_regular_summary())
        rows.extend(row for row in mn_rows if row["cohort"] == mn_cohort)
        clean = []
        for row in rows:
            try:
                clean.append({"model_id": row["model_id"],
                              "log_loss": float(row["log_loss"]),
                              "brier": float(row.get("brier", "inf"))})
            except (KeyError, ValueError):
                continue
        scores[label] = clean
    return scores


def plot_leaderboards(scores):
    fig, axes = plt.subplots(1, 3, figsize=(14, 5.4))
    for axis, (cohort, rows) in zip(axes, scores.items()):
        top = sorted(rows, key=lambda row: (row["log_loss"], row["brier"], row["model_id"]))[:6]
        top = list(reversed(top))
        values = [row["log_loss"] for row in top]
        labels = [row["model_id"] for row in top]
        colors = ["#147D64" if i == len(top) - 1 else "#86A9C8" for i in range(len(top))]
        axis.barh(labels, values, color=colors, height=0.68)
        axis.set_title(cohort, loc="left", fontweight="bold")
        axis.set_xlabel("Log Loss (lower is better)")
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        lo, hi = min(values), max(values)
        pad = max((hi - lo) * 0.24, 0.004)
        axis.set_xlim(lo - pad * 0.45, hi + pad)
        for index, value in enumerate(values):
            axis.text(value + pad * 0.06, index, f"{value:.4f}", va="center", fontsize=9)
    fig.suptitle("Best Log Loss models in each evaluation set", x=0.06, ha="left", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "leaderboard_top_models.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_history_gain():
    rows = read_csv(MN_REPORT)
    model_losses = {}
    for row in rows:
        model_losses[(row["cohort"], row["model_id"])] = float(row["log_loss"])
    cohort_names = list(MN_COHORTS)
    cohorts = list(MN_COHORTS.values())
    pairs = [(series, history) for series in ("M", "N") for history in (5, 10, 15)]
    matrix = np.full((len(pairs), len(cohorts)), np.nan)
    for row_index, (series, history) in enumerate(pairs):
        for col_index, cohort in enumerate(cohorts):
            gains = []
            for weight in "ULEC":
                zero = model_losses.get((cohort, f"{series}0{weight}"))
                longer = model_losses.get((cohort, f"{series}{history}{weight}"))
                if zero is not None and longer is not None:
                    gains.append(zero - longer)
            if gains:
                matrix[row_index, col_index] = float(np.mean(gains))
    bound = np.nanmax(np.abs(matrix))
    fig, axis = plt.subplots(figsize=(8.3, 5.6))
    image = axis.imshow(matrix, cmap="RdYlGn", vmin=-bound, vmax=bound, aspect="auto")
    axis.set_xticks(range(len(cohort_names)), cohort_names)
    axis.set_yticks(range(len(pairs)), [f"{series}{history}" for series, history in pairs])
    axis.set_title("Mean history gain across four weighting rules", loc="left", fontweight="bold")
    axis.set_xlabel("Evaluation set")
    axis.set_ylabel("Model family and history length")
    for y in range(matrix.shape[0]):
        for x in range(matrix.shape[1]):
            value = matrix[y, x]
            label = "—" if np.isnan(value) else f"{value:+.4f}"
            axis.text(x, y, label, ha="center", va="center", fontsize=9,
                      color="black" if abs(value) < bound * 0.7 else "white")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.045, pad=0.04)
    colorbar.set_label("Log Loss(0) − Log Loss(H); positive means history helped")
    fig.tight_layout()
    fig.savefig(FIGURES / "history_length_gain.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_rating_bands():
    rows = []
    for row in read_csv(RATING_BANDS):
        if row["group"] != "all":
            continue
        try:
            lo, hi = map(int, row["band"].split("-"))
        except ValueError:
            continue
        if hi - lo == 200:
            rows.append(row)
    rows.sort(key=lambda row: int(row["band"].split("-")[0]))
    bands = [row["band"].replace("-", "–") for row in rows]
    fig, axis = plt.subplots(figsize=(11, 5.1))
    for column, label, color in (
        ("B2_LL", "B2 · ratings + clock", "#147D64"),
        ("T0L_LL", "T0L · no history", "#365F91"),
        ("T15L_LL", "T15L · 15-game history", "#C05A47"),
    ):
        axis.plot(bands, [float(row[column]) for row in rows], marker="o", linewidth=2,
                  markersize=5, label=label, color=color)
    axis.set_title("Ordinary 3+0 Log Loss by focal-player rating band", loc="left", fontweight="bold")
    axis.set_xlabel("Rating band")
    axis.set_ylabel("Log Loss (lower is better)")
    axis.grid(axis="y", alpha=0.22)
    axis.legend(frameon=False, ncol=3, loc="upper left")
    axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES / "regular_blitz_rating_bands.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def plot_architecture_comparison(scores):
    tt_names = ("2025 TT", "2026 TT")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True)
    comparison_rows = []
    all_deltas = []
    for axis, cohort in zip(axes, tt_names):
        by_id = {row["model_id"]: row["log_loss"] for row in scores[cohort]}
        labels, deltas = [], []
        for new_family, old_family in (("M", "T"), ("N", "P")):
            diffs = []
            for history in (0, 5, 10, 15):
                for weight in "ULEC":
                    causal = by_id.get(f"{new_family}{history}{weight}")
                    encoder = by_id.get(f"{old_family}{history}{weight}")
                    if causal is not None and encoder is not None:
                        diffs.append(causal - encoder)
            labels.append(f"{new_family} − {old_family}")
            deltas.append(float(np.mean(diffs)))
        comparison_rows.append((axis, cohort, labels, deltas))
        all_deltas.extend(deltas)

    span = max(abs(value) for value in all_deltas)
    padding = max(span * 0.30, 0.0002)
    limit = span + padding
    for axis, cohort, labels, deltas in comparison_rows:
        colors = ["#147D64" if value < 0 else "#C05A47" for value in deltas]
        axis.barh(labels, deltas, color=colors, height=0.5)
        axis.axvline(0, color="#4A4A4A", linewidth=1)
        axis.set_title(cohort, loc="left", fontweight="bold")
        axis.set_xlabel("Mean paired Log Loss difference")
        axis.grid(axis="x", alpha=0.22)
        axis.set_axisbelow(True)
        axis.set_xlim(-limit, limit)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
        axis.xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        for y, value in enumerate(deltas):
            if value < 0:
                axis.text(value * 0.5, y, f"{value:+.6f}", va="center",
                          ha="center", color="white", fontsize=9, fontweight="bold")
            else:
                axis.text(value + 0.00008, y, f"{value:+.6f}", va="center",
                          ha="left", fontsize=9)
    fig.suptitle("Causal Transformer minus encoder, matched by history and weighting",
                 x=0.06, ha="left", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIGURES / "architecture_comparison.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    scores = load_cohort_scores()
    plot_leaderboards(scores)
    plot_history_gain()
    plot_rating_bands()
    plot_architecture_comparison(scores)
    for path in sorted(FIGURES.glob("*.png")):
        print(path.relative_to(ROOT), path.stat().st_size)


if __name__ == "__main__":
    main()
