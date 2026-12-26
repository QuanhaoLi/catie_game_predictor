"""Select sparse account-month requests from already observed low-rated opponents."""
import argparse
import calendar
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


def _digest(seed, username, month):
    return hashlib.sha256(f"{seed}|{username}|{month}".encode()).hexdigest()


def build_roster(db_path, tt_db, out_dir, max_requests=4000,
                 rating_low=0, rating_high=500, seed=42):
    """Use opponent identities and ratings already visible in cached 2026 archives.

    A selected opponent's month archive is then requested once. Final dataset
    inclusion still uses that player's own pre-target rating and 15-game pack
    validation; the opponent's postgame rating only discovers candidate months.
    """
    db = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("ATTACH DATABASE ? AS tt", (str(Path(tt_db).resolve()),))
    identities = {}
    ambiguous = set()
    for pid, username, alias, canonical in db.execute(
            "SELECT pid,username,alias,canonical_username FROM players"):
        for name in (username, alias, canonical):
            if not name:
                continue
            key = str(name).strip().lower()
            value = (int(pid), str(canonical or username).strip().lower())
            if key in identities and identities[key][0] != value[0]:
                ambiguous.add(key)
            else:
                identities[key] = value
    for pid, username, alias, canonical in db.execute(
            "SELECT pid,username,alias,canonical_username FROM tt.players"):
        for name in (username, alias, canonical):
            if not name:
                continue
            key = str(name).strip().lower()
            value = (int(pid), str(canonical or username).strip().lower())
            if key in identities and identities[key][0] != value[0]:
                ambiguous.add(key)
            else:
                identities[key] = value
    downloaded = {(int(pid), str(ym)) for pid, ym in db.execute(
        "SELECT pid,ym FROM archive_manifest WHERE status='downloaded' AND substr(ym,1,4)='2026'")}
    downloaded.update((int(pid), str(ym)) for pid, ym in db.execute(
        "SELECT pid,ym FROM tt.archive_manifest WHERE status='downloaded' AND substr(ym,1,4)='2026'"))

    start = calendar.timegm(datetime(2026, 1, 1, tzinfo=timezone.utc).timetuple())
    end = calendar.timegm(datetime(2026, 12, 26, tzinfo=timezone.utc).timetuple())
    evidence = Counter()
    query = """SELECT z.wn,z.bn,z.jw,z.jb,z.start FROM games z
        WHERE z.start>=? AND z.start<? AND z.finish<? AND z.rated=1 AND z.yw IN (0,1,2)
          AND z.bad='' AND coalesce(z.conflict,0)=0 AND coalesce(trim(z.tour),'')=''
          AND NOT EXISTS (SELECT 1 FROM tt.tt_games t WHERE t.game_id=z.g)"""
    for white, black, white_post, black_post, game_start in db.execute(query, (start, end, end)):
        month = datetime.fromtimestamp(int(game_start), timezone.utc).strftime("%Y-%m")
        for username, rating in ((str(white or "").strip().lower(), white_post),
                                 (str(black or "").strip().lower(), black_post)):
            if not username or rating is None or not rating_low <= int(rating) < rating_high:
                continue
            identity = identities.get(username) if username not in ambiguous else None
            pid = identity[0] if identity else None
            if pid is not None and (pid, month) in downloaded:
                continue
            evidence[(username, month)] += 1
    db.close()
    if max_requests < 1:
        raise ValueError("max_requests must be positive")

    by_month = defaultdict(list)
    for (username, month), count in evidence.items():
        identity = identities.get(username) if username not in ambiguous else None
        by_month[month].append({"username": username,
            "player_id": identity[0] if identity else None,
            "canonical_username": identity[1] if identity else username,
            "month": month, "evidence_games": int(count)})
    for month in by_month:
        by_month[month].sort(key=lambda item: (-item["evidence_games"],
            _digest(seed, item["username"], item["month"])))

    selected = []
    used_users = set()
    monthly_goal = (max_requests + 11) // 12
    for month in sorted(by_month):
        count = 0
        for item in by_month[month]:
            if len(selected) >= max_requests or count >= monthly_goal:
                break
            if item["username"] in used_users:
                continue
            selected.append(item); used_users.add(item["username"]); count += 1
    if len(selected) < max_requests:
        remaining = [item for month in by_month for item in by_month[month]
                     if item["username"] not in used_users]
        remaining.sort(key=lambda item: (-item["evidence_games"],
            _digest(seed, item["username"], item["month"])))
        for item in remaining[:max_requests - len(selected)]:
            selected.append(item); used_users.add(item["username"])

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    roster = out_dir / "roster.csv"
    with roster.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("username", "player_id", "canonical_username", "sources", "cohort_batch", "requested_months"))
        for item in sorted(selected, key=lambda x: x["username"]):
            writer.writerow((item["username"], item["player_id"] or "", item["canonical_username"],
                "2026_observed_low_rating_opponent", "casual_2026_0_500_opponents",
                json.dumps([item["month"]])))
    detail = out_dir / "selected_player_months.csv"
    with detail.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("username", "player_id", "canonical_username", "month", "evidence_games"))
        writer.writeheader(); writer.writerows(selected)
    month_counts = Counter(item["month"] for item in selected)
    manifest = {"schema": "casual_low_opponent_month_queue_v1", "seed": seed,
        "rating_band_evidence": [rating_low, rating_high],
        "selection": "one observed opponent account-month per username, balanced by UTC month and ranked by evidence-game count",
        "candidate_account_months": len(evidence), "candidate_usernames": len({user for user, _ in evidence}),
        "selected_account_months": len(selected), "unique_usernames": len(used_users),
        "known_player_ids": sum(item["player_id"] is not None for item in selected),
        "profile_requests_expected": sum(item["player_id"] is None for item in selected),
        "archive_requests_expected": len(selected), "evidence_games": int(sum(item["evidence_games"] for item in selected)),
        "month_counts": dict(sorted(month_counts.items()))}
    (out_dir / "plan.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("tt_db", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-requests", type=int, default=4000)
    parser.add_argument("--rating-low", type=int, default=0)
    parser.add_argument("--rating-high", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = build_roster(args.db, args.tt_db, args.out, args.max_requests,
        args.rating_low, args.rating_high, args.seed)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
