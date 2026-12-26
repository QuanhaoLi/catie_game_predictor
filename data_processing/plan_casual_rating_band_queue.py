"""Plan a compact 2026 casual-Blitz archive queue from existing 2025 windows."""
import argparse
import calendar
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data_processing.pack import readbin


BANDS = ((0, 500), (500, 1000), (1000, 1500),
         (1500, 2000), (2000, 2500), (2500, 3000))


def _month_start(year, month):
    return calendar.timegm(datetime(year, month, 1, tzinfo=timezone.utc).timetuple())


def _hash(seed, *parts):
    return hashlib.sha256((str(seed) + "|" + "|".join(map(str, parts))).encode()).hexdigest()


def build_plan(db_path, train_bin, out_dir, target_views=150_000,
               forecast_multiplier=1.5, max_months_per_player=3, seed=42,
               exclude_roster=None, bands=None, tt_cache_db=None,
               include_noncore=False):
    """Select sparse account-months, forecasting with eligible 2025 target yields.

    Each source month in 2025 maps to the same month in 2026. A candidate is a
    valid packed 15-history view whose target was rated Standard Blitz, had a
    resolved result, and has no tournament marker. The actual packer remains
    responsible for 2026 continuity and rating-window validation.
    """
    db = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    players = {}
    player_sql = "SELECT pid,username,canonical_username,coalesce(is_core_player,1) FROM players"
    if not include_noncore:
        player_sql += " WHERE coalesce(is_core_player,1)=1"
    for pid, username, canonical, is_core in db.execute(player_sql):
        if username:
            players[int(pid)] = (str(username).strip().lower(),
                                 str(canonical or username).strip().lower())
    start, end = _month_start(2025, 1), _month_start(2026, 1)
    eligible_rows = db.execute("""SELECT g FROM games
        WHERE start>=? AND start<? AND rated=1 AND yw IN (0,1,2)
          AND coalesce(trim(tour),'')='' AND coalesce(trim(bad),'')=''
          AND coalesce(conflict,0)=0""", (start, end))
    eligible = np.fromiter((row[0] for row in eligible_rows), dtype=np.int64)
    db.close()
    eligible.sort()
    if not len(eligible):
        raise ValueError("no eligible 2025 casual Blitz games in index")

    rows = readbin(train_bin)
    month_edges = np.array([_month_start(2025, m) for m in range(1, 13)] + [end], dtype=np.int64)
    if bands is None:
        bands = BANDS
    bands = tuple(bands)
    if not bands or any(band not in BANDS for band in bands):
        raise ValueError("bands must be selected from 500-1000 and 1000-1500")
    counts = {band: defaultdict(Counter) for band in bands}
    for offset in range(0, len(rows), 250_000):
        block = rows[offset:offset + 250_000]
        game_ids = block["g"]
        loc = np.searchsorted(eligible, game_ids)
        clipped = np.minimum(loc, len(eligible) - 1)
        allowed = (loc < len(eligible)) & (eligible[clipped] == game_ids)
        month_idx = np.searchsorted(month_edges, block["t"], side="right") - 1
        base = allowed & (block["t"] >= start) & (block["t"] < end) & (month_idx >= 0) & (month_idx < 12)
        for band in bands:
            mask = base & (block["r"] >= band[0]) & (block["r"] < band[1])
            if not np.any(mask):
                continue
            selected = block[mask]
            months = month_idx[mask]
            for pid, mon in zip(selected["pid"], months):
                if int(pid) in players:
                    counts[band][int(mon)][int(pid)] += 1

    excluded = set()
    if exclude_roster:
        paths = [exclude_roster] if isinstance(exclude_roster, (str, Path)) else exclude_roster
        for exclude_path in paths:
            with Path(exclude_path).open(encoding="utf-8-sig") as handle:
                for row in csv.DictReader(handle):
                    pid = int(row["player_id"])
                    excluded.update((pid, str(month)) for month in json.loads(row["requested_months"]))
    if tt_cache_db:
        cache = sqlite3.connect(Path(tt_cache_db).resolve().as_uri() + "?mode=ro", uri=True)
        cache_sql = """SELECT m.pid,m.ym FROM archive_manifest m JOIN players p USING(pid)
                WHERE substr(m.ym,1,4)='2026' AND m.status='downloaded'"""
        if not include_noncore:
            cache_sql += " AND coalesce(p.is_core_player,0)=1"
        for pid, ym in cache.execute(cache_sql):
            if int(pid) in players:
                excluded.add((int(pid), str(ym)))
        cache.close()
    quota = int(np.ceil(target_views * forecast_multiplier / 12))
    selected_by_band = {}
    reports = {}
    for band in bands:
        chosen = []
        use_by_pid = Counter()
        month_reports = []
        for mon in range(12):
            candidates = counts[band].get(mon, Counter())
            month_name = f"2026-{mon + 1:02d}"
            ordered = sorted((pid for pid in candidates if (pid, month_name) not in excluded), key=lambda pid: (
                -candidates[pid], _hash(seed, band[0], mon + 1, pid)))
            predicted = 0
            month_chosen = []
            for cap in range(1, max_months_per_player + 1):
                for pid in ordered:
                    if predicted >= quota:
                        break
                    if pid in month_chosen or use_by_pid[pid] >= cap:
                        continue
                    month_chosen.append(pid)
                    use_by_pid[pid] += 1
                    predicted += candidates[pid]
                if predicted >= quota:
                    break
            for pid in month_chosen:
                username, canonical = players[pid]
                chosen.append({"username": username, "canonical_username": canonical,
                    "player_id": pid, "month": month_name,
                    "historical_views": int(candidates[pid]), "band": f"{band[0]}-{band[1]}"})
            month_reports.append({"month": f"2026-{mon + 1:02d}",
                "candidate_players": len(candidates), "historical_views_available": int(sum(candidates.values())),
                "selected_player_months": len(month_chosen), "forecast_views": predicted,
                "forecast_quota": quota, "shortfall": max(0, quota - predicted)})
        selected_by_band[band] = chosen
        reports[f"{band[0]}-{band[1]}"] = {
            "candidate_player_months": sum(len(v) for v in counts[band].values()),
            "historical_views_available": int(sum(sum(c.values()) for c in counts[band].values())),
            "selected_player_months": len(chosen),
            "forecast_views": int(sum(item["historical_views"] for item in chosen)),
            "forecast_multiplier": forecast_multiplier,
            "months": month_reports,
        }

    merged = {}
    for chosen in selected_by_band.values():
        for item in chosen:
            key = item["username"]
            entry = merged.setdefault(key, {"username": key, "player_id": item["player_id"],
                "canonical_username": item["canonical_username"], "sources": "rating_band_2026_casual",
                "cohort_batch": "casual_2026_rating_bands", "months": set()})
            entry["months"].add(item["month"])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    roster = out_dir / "roster.csv"
    with roster.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("username", "player_id", "canonical_username", "sources", "cohort_batch", "requested_months"))
        for entry in sorted(merged.values(), key=lambda item: item["username"]):
            writer.writerow((entry["username"], entry["player_id"], entry["canonical_username"],
                entry["sources"], entry["cohort_batch"], json.dumps(sorted(entry["months"]))))
    detail = out_dir / "planned_player_months.csv"
    with detail.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("username", "canonical_username", "player_id", "month", "historical_views", "band"))
        writer.writeheader()
        for band in bands:
            writer.writerows(selected_by_band[band])
    unique_requests = {(item["player_id"], item["month"])
        for chosen in selected_by_band.values() for item in chosen}
    manifest = {"schema": "casual_rating_band_queue_v1", "seed": seed,
        "target_views_per_band": target_views, "forecast_multiplier": forecast_multiplier,
        "selection": "same-month 2025 valid 15-history player yields; rated non-tournament Blitz only",
        "rating_policy": "mixed_rating_proxy_v1",
        "excluded_account_months": len(excluded),
        "band_player_month_rows": sum(len(x) for x in selected_by_band.values()),
        "api_calls_planned": len(unique_requests),
        "unique_accounts": len(merged), "bands": reports}
    (out_dir / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("train_bin", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-views", type=int, default=150_000)
    parser.add_argument("--forecast-multiplier", type=float, default=1.5)
    parser.add_argument("--max-months-per-player", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exclude-roster", type=Path,
        action="append", default=[],
        help="exclude every account-month already present in another queue roster")
    parser.add_argument("--tt-cache-db", type=Path,
        help="also exclude 2026 account-months already present in the TT archive index")
    parser.add_argument("--include-noncore",action="store_true",
        help="allow account-month candidates from non-core indexed players")
    parser.add_argument("--bands", nargs="+", choices=tuple(f"{lo}-{hi}" for lo, hi in BANDS),
        help="rating buckets to plan; defaults to both")
    args = parser.parse_args()
    bands = None if not args.bands else tuple(tuple(map(int, value.split("-"))) for value in args.bands)
    result = build_plan(args.db, args.train_bin, args.out, args.target_views,
        args.forecast_multiplier, args.max_months_per_player, args.seed, args.exclude_roster,
        bands, args.tt_cache_db, args.include_noncore)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
