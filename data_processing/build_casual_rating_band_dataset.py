"""Index a sparse 2026 account-month queue and write exact-size rating buckets."""
import argparse
import calendar
import csv
import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from data_processing.index_games import index
from data_processing.pack import ROW, pack, readbin
from data_processing.rating_history import build_history, build_proxy


BANDS = ((0, 500), (500, 1000), (1000, 1500),
         (1500, 2000), (2000, 2500), (2500, 3000))
TARGET_EID = 20261225


def _utc_stamp(text):
    return calendar.timegm(datetime.strptime(text, "%Y-%m-%d").replace(
        tzinfo=timezone.utc).timetuple())


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_events(db_path, tt_db, out, end_date):
    out = Path(out)
    db = sqlite3.connect(db_path)
    if tt_db and Path(tt_db).is_file():
        db.execute("ATTACH DATABASE ? AS tt", (str(Path(tt_db).resolve()),))
        exclude = "AND NOT EXISTS (SELECT 1 FROM tt.tt_games t WHERE t.game_id=z.g)"
    else:
        exclude = ""
    start, end = _utc_stamp("2026-01-01"), _utc_stamp(end_date)
    rows = db.execute(f"""SELECT z.g FROM games z
        WHERE z.start>=? AND z.start<? AND z.finish<? AND z.start>0 AND z.finish>z.start
          AND z.rated=1 AND z.yw IN (0,1,2) AND z.bad='' AND coalesce(z.conflict,0)=0
          AND coalesce(trim(z.tour),'')='' {exclude}
        ORDER BY z.start,z.g""", (start, end, end)).fetchall()
    db.close()
    if not rows:
        raise ValueError("no eligible 2026 casual target games after exclusions")
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("g", "eid", "split"))
        writer.writerows((int(g), TARGET_EID, "test") for (g,) in rows)
    return len(rows)


def _mark_unknown_months(db_path, raw_root, roster_paths, extra_months=None):
    requested = {}
    marker_by_name = {}
    for marker in Path(raw_root).glob("*/index.json"):
        try:
            info = json.loads(marker.read_text(encoding="utf-8"))
            pid = int(info["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        for name in (info.get("username"), info.get("alias"),
                     info.get("original_username"), info.get("canonical_username")):
            if name:
                marker_by_name[str(name).strip().lower()] = pid
    for roster_path in roster_paths:
        with Path(roster_path).open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                player_id = str(row.get("player_id") or "").strip()
                if player_id:
                    pid = int(player_id)
                else:
                    username = str(row.get("canonical_username") or row.get("username") or "").strip().lower()
                    pid = marker_by_name.get(username)
                    if pid is None:
                        continue
                requested.setdefault(pid, set()).update(json.loads(row["requested_months"]))
    cached_months = {int(pid): set(map(str, months)) for pid, months in (extra_months or {}).items()}
    for pid, months in cached_months.items():
        requested.setdefault(int(pid), set()).update(map(str, months))
    db = sqlite3.connect(db_path)
    marked = 0
    for pid, months in requested.items():
        marker = Path(raw_root) / str(pid) / "index.json"
        if not marker.is_file():
            continue
        info = json.loads(marker.read_text(encoding="utf-8"))
        for month in range(1, 13):
            ym = f"2026-{month:02d}"
            meta = info.get("months", {}).get(ym, {})
            if ym in cached_months.get(pid, set()) or (ym in months and meta.get("sha256")):
                db.execute("DELETE FROM gaps WHERE pid=? AND ym=?", (pid, ym))
            else:
                reason = "archive_not_requested" if ym not in months else "archive_confirmed_missing"
                db.execute("INSERT OR REPLACE INTO gaps(pid,ym,reason) VALUES (?,?,?)", (pid, ym, reason))
                marked += 1
    db.commit()
    db.close()
    return marked


def _merge_tt_archive_cache(db_path, tt_db):
    """Reuse downloaded participant archives and history from the TT index."""
    if not tt_db or not Path(tt_db).is_file():
        return {"players": 0, "downloaded_months": 0, "mismatched_duplicate_games": 0}, {}
    db = sqlite3.connect(db_path)
    db.execute("ATTACH DATABASE ? AS tt", (str(Path(tt_db).resolve()),))
    db.execute("INSERT OR IGNORE INTO players SELECT * FROM tt.players")
    db.execute("INSERT OR IGNORE INTO spans SELECT * FROM tt.spans")
    db.execute("""CREATE TEMP TABLE tt_archive_months(
        pid INTEGER,ym TEXT,status TEXT,sha256 TEXT,game_count INTEGER,error TEXT,
        PRIMARY KEY(pid,ym))""")
    db.execute("""INSERT INTO tt_archive_months
        SELECT a.pid,a.ym,a.status,a.sha256,a.game_count,a.error
        FROM tt.archive_manifest a
        WHERE a.ym>='2024-01' AND a.ym<'2027-01'""")
    downloaded = db.execute("SELECT count(*) FROM tt_archive_months WHERE status='downloaded'").fetchone()[0]
    compared = db.execute("""SELECT count(DISTINCT t.g) FROM tt.games t
        JOIN main.games m USING(g) JOIN tt.archive_membership am ON am.g=t.g
        JOIN tt_archive_months c ON c.pid=am.pid AND c.ym=am.ym AND c.status='downloaded'""").fetchone()[0]
    differing = db.execute("""SELECT count(DISTINCT t.g) FROM tt.games t JOIN main.games m USING(g)
        JOIN tt.archive_membership am ON am.g=t.g
        JOIN tt_archive_months c ON c.pid=am.pid AND c.ym=am.ym AND c.status='downloaded'
        WHERE NOT (m.wn IS t.wn AND m.bn IS t.bn AND m.start IS t.start AND m.finish IS t.finish
          AND m.base IS t.base AND m.inc IS t.inc AND m.yw IS t.yw AND m.jw IS t.jw
          AND m.jb IS t.jb AND m.hw IS t.hw AND m.hb IS t.hb AND m.rated IS t.rated
          AND m.tour IS t.tour AND m.bad IS t.bad)""").fetchone()[0]
    if differing:
        db.execute("""UPDATE main.games SET conflict=1 WHERE g IN (
          SELECT t.g FROM tt.games t JOIN main.games m USING(g)
          JOIN tt.archive_membership am ON am.g=t.g
          JOIN tt_archive_months c ON c.pid=am.pid AND c.ym=am.ym AND c.status='downloaded'
          WHERE NOT (m.wn IS t.wn AND m.bn IS t.bn AND m.start IS t.start AND m.finish IS t.finish
            AND m.base IS t.base AND m.inc IS t.inc AND m.yw IS t.yw AND m.jw IS t.jw
            AND m.jb IS t.jb AND m.hw IS t.hw AND m.hb IS t.hb AND m.rated IS t.rated
            AND m.tour IS t.tour AND m.bad IS t.bad))""")
    db.execute("""INSERT OR IGNORE INTO games
        SELECT DISTINCT g.* FROM tt.games g
        JOIN tt.archive_membership am ON am.g=g.g
        JOIN tt_archive_months c ON c.pid=am.pid AND c.ym=am.ym AND c.status='downloaded'""")
    db.execute("""INSERT OR IGNORE INTO owners(pid,g,side)
        SELECT DISTINCT o.pid,o.g,o.side FROM tt.owners o
        JOIN tt.archive_membership am ON am.pid=o.pid AND am.g=o.g
        JOIN tt_archive_months c ON c.pid=am.pid AND c.ym=am.ym AND c.status='downloaded'""")
    db.execute("""INSERT OR IGNORE INTO archive_membership(pid,g,ym)
        SELECT am.pid,am.g,am.ym FROM tt.archive_membership am
        JOIN tt_archive_months c ON c.pid=am.pid AND c.ym=am.ym AND c.status='downloaded'""")
    db.execute("""INSERT OR IGNORE INTO archive_manifest(pid,ym,status,sha256,game_count,error)
        SELECT pid,ym,status,sha256,game_count,error FROM tt_archive_months""")
    extra_months = {}
    pids = [row[0] for row in db.execute("SELECT DISTINCT pid FROM tt_archive_months").fetchall()]
    calendar_months = [f"{year:04d}-{month:02d}" for year in range(2024, 2027)
                       for month in range(1, 13)]
    for pid in pids:
        for ym in calendar_months:
            known = db.execute("SELECT status FROM archive_manifest WHERE pid=? AND ym=?",
                               (pid, ym)).fetchone()
            if known and known[0] == "downloaded":
                db.execute("DELETE FROM gaps WHERE pid=? AND ym=?", (pid, ym))
            else:
                db.execute("INSERT OR REPLACE INTO gaps(pid,ym,reason) VALUES (?,?,?)",
                           (pid, ym, "archive_not_downloaded_in_merged_snapshot"))
        known = {ym for (ym,) in db.execute(
            "SELECT ym FROM archive_manifest WHERE pid=? AND ym LIKE '2026-%' AND status='downloaded'", (pid,))}
        if known:
            extra_months[int(pid)] = known
    db.commit()
    game_rows = db.execute("SELECT count(*) FROM games WHERE start>=? AND start<?",
        (_utc_stamp("2026-01-01"), _utc_stamp("2027-01-01"))).fetchone()[0]
    players = len(pids)
    db.close()
    return {"players": players, "downloaded_months": int(downloaded),
            "tt_games_overlapping_main": int(compared), "mismatched_duplicate_games": int(differing),
            "main_2026_game_rows_after_merge": int(game_rows)}, extra_months


def _extract_exact(input_path, output_dir, target_views, seed):
    data = readbin(input_path)
    if np.any(data["x"][:, 15, 2:5] != 0):
        raise ValueError("current target result channels must be zero")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {}
    used_keys = set()
    for low, high in BANDS:
        all_indices = []
        for start in range(0, len(data), 250_000):
            block = data[start:start + 250_000]
            mask = (block["r"] >= low) & (block["r"] < high)
            all_indices.extend((np.flatnonzero(mask) + start).tolist())
        if len(all_indices) < target_views:
            raise ValueError(f"{low}-{high}: only {len(all_indices)} valid views, need {target_views}")
        ranked = sorted(all_indices, key=lambda i: hashlib.sha256(
            f"{seed}|{int(data[i]['g'])}|{int(data[i]['pid'])}".encode()).digest())
        chosen = np.sort(np.asarray(ranked[:target_views], dtype=np.int64))
        keys = [(int(data[i]["g"]), int(data[i]["pid"])) for i in chosen]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{low}-{high}: duplicate (game, player) target views")
        used_keys.update(keys)
        path = output_dir / f"{low}_{high}" / "train.bin"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            for start in range(0, len(chosen), 250_000):
                handle.write(data[chosen[start:start + 250_000]].tobytes())
        rows = data[chosen]
        labels = np.bincount(rows["y"], minlength=3)
        monthly = {}
        for value in rows["t"]:
            month = datetime.fromtimestamp(int(value), timezone.utc).strftime("%Y-%m")
            monthly[month] = monthly.get(month, 0) + 1
        report[f"{low}-{high}"] = {
            "valid_views_before_sample": len(all_indices),
            "selected_views": len(chosen),
            "distinct_games": int(len(np.unique(rows["g"]))),
            "players": int(len(np.unique(rows["pid"]))),
            "labels_wdl": labels.astype(int).tolist(),
            "views_by_month": dict(sorted(monthly.items())),
            "file": str(path), "bytes": path.stat().st_size, "sha256": _sha256(path),
        }
    return report


def build_dataset(base_db, raw_root, roster, tt_db, work_db, out_dir,
                  end_date="2026-12-26", target_views=150_000, seed=42,
                  extra_rosters=(), reuse_work_db=False):
    base_db, raw_root, roster = map(Path, (base_db, raw_root, roster))
    work_db, out_dir = Path(work_db), Path(out_dir)
    extra_rosters = tuple(map(Path, extra_rosters))
    progress_path = raw_root / "progress.json"
    if not progress_path.is_file():
        raise FileNotFoundError("collector progress is missing")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    if progress.get("completed_accounts") != progress.get("selected_shard_accounts"):
        raise RuntimeError("collection is still running or incomplete")
    if progress.get("failed_accounts", 0):
        raise RuntimeError("collection has failed accounts; inspect progress before packing")
    if out_dir.exists():
        raise FileExistsError("refusing to overwrite an existing dataset")
    if reuse_work_db:
        if not work_db.is_file():
            raise FileNotFoundError("reuse requested but working database is missing")
    else:
        if work_db.exists():
            raise FileExistsError("refusing to overwrite an existing working database")
        work_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_db, work_db)
    out_dir.mkdir(parents=True)
    index(raw_root, work_db, append=True, complete_only=True, finalize=True, cohort=roster,
          is_core_player=True)
    tt_cache_summary, tt_cache_months = _merge_tt_archive_cache(work_db, tt_db)
    marked_gaps = _mark_unknown_months(work_db, raw_root, (roster, *extra_rosters), tt_cache_months)

    metadata = out_dir / "metadata"
    metadata.mkdir()
    events = metadata / "casual_targets.csv"
    target_games = _write_events(work_db, tt_db, events, end_date)
    build_history(work_db)
    build_proxy(work_db, "mixed_rating_proxy_v1", "2026-01-01", "2027-01-01", events=events)

    candidate_dir = out_dir / "candidate_pack"
    pack(SimpleNamespace(db=work_db, out=candidate_dir, rating_policy="mixed_rating_proxy_v1",
        target_split="validation", events=events, blocked=None, pre=None))
    candidate = candidate_dir / "test.bin"
    sampled = _extract_exact(candidate, out_dir / "buckets", target_views, seed)
    manifest = {"schema": "casual_2026_rating_bands_v1", "rating_policy": "mixed_rating_proxy_v1",
        "target_scope": "rated Standard Blitz, non-tournament; start >= 2026-01-01 UTC and finish < " + end_date + " UTC (exclusive)",
        "test_exclusion": "all game IDs present in indexes/tt2026_v1.sqlite tt_games",
        "history": "15 continuous account-view games; unrequested or missing 2026 months are explicit gaps",
        "sampling": f"exact {target_views} views per bucket, SHA256(seed|game_id|player_id), seed={seed}",
        "target_games_in_event_list": target_games, "explicit_unknown_month_gaps": marked_gaps,
        "reused_tt_archive_cache": tt_cache_summary,
        "rating_buckets": sampled, "source_database": str(base_db),
        "working_database": str(work_db), "events_sha256": _sha256(events)}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lines = ["# 2026 Casual Blitz Rating Band Dataset", "",
        "Target views use a 15-game rolling history, focal pregame rating, and opponent postgame rating under `mixed_rating_proxy_v1`.",
        f"Targets are rated Standard Blitz games with no tournament marker, starting on 2026-01-01 UTC and finishing before {end_date} UTC (exclusive); all IDs listed in the 2026 Titled Tuesday index are excluded.",
        "The downloaded sample used only selected player-month archive requests. Unknown months are marked as history gaps.", "",
        "| Focal rating band | Valid views before sampling | Selected views | Games | Accounts | W / D / L |",
        "|---|---:|---:|---:|---:|---:|"]
    for band, item in sampled.items():
        w, d, l = item["labels_wdl"]
        lines.append(f"| {band} | {item['valid_views_before_sample']:,} | {item['selected_views']:,} | {item['distinct_games']:,} | {item['players']:,} | {w:,} / {d:,} / {l:,} |")
    lines.extend(["", "## Monthly selected views", ""])
    for band, item in sampled.items():
        lines.extend([f"### {band}", "", "| Month | Views |", "|---|---:|"])
        lines.extend(f"| {month} | {count:,} |" for month, count in item["views_by_month"].items())
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-db", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--roster", type=Path, required=True)
    parser.add_argument("--tt-db", type=Path, required=True)
    parser.add_argument("--work-db", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--end-date", default="2026-12-26")
    parser.add_argument("--target-views", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--extra-roster", type=Path, action="append", default=[],
        help="additional account-month queue CSV used to reconstruct requested history coverage")
    parser.add_argument("--reuse-work-db", action="store_true",
        help="append new archives into an existing working DB instead of copying the base DB")
    args = parser.parse_args()
    result = build_dataset(args.base_db, args.raw_root, args.roster, args.tt_db,
        args.work_db, args.out, args.end_date, args.target_views, args.seed,
        args.extra_roster, args.reuse_work_db)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
