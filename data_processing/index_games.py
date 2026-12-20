"""Turn frozen account-month snapshots into an auditable SQLite index."""
import argparse, calendar, csv, gzip, json, re, sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from data_processing.collect import digest

UTC = timezone.utc
DRAW = {"agreed","stalemate","repetition","insufficient","50move","timevsinsufficient"}
LOSS = {"checkmated","timeout","resigned","lose","abandoned"}

def stamp(ym):
    return calendar.timegm(datetime.strptime(ym,"%Y-%m").timetuple())

def header(pgn):
    tags = {}
    for line in pgn.lstrip().splitlines():
        if not line.startswith("["):
            break
        m = re.fullmatch(r'\[(\w+)\s+"(.*)"\]\s*', line)
        if m:
            tags[m[1]] = m[2]
    return tags

def result(w,b):
    if w == "win" and b in LOSS:
        return 0
    if w in DRAW and b in DRAW:
        return 1
    if b == "win" and w in LOSS:
        return 2
    return -1

def parse(g, aliases):
    end = int(g["end_time"])
    m = re.search(r"/(?:game/live|live/game)/(\d+)/?$",urlsplit(g["url"]).path)
    if m is None:
        raise ValueError("unknown id")
    gid = int(m.group(1))
    w,b = g["white"],g["black"]
    wn,bn = w["username"].lower(),b["username"].lower()
    if int(wn in aliases) + int(bn in aliases) != 1:
        raise ValueError("ambiguous side")
    side = int(bn in aliases)
    if "pgn_start" in g:
        try: start=int(g.get("pgn_start") or 0)
        except (TypeError,ValueError): start=0
        h={"UTCDate":"","UTCTime":"","Result":g.get("pgn_result"),
           "White":g.get("pgn_white"),"Black":g.get("pgn_black"),
           "WhiteElo":g.get("pgn_white_elo"),"BlackElo":g.get("pgn_black_elo")}
    else:
        h = header(g.get("pgn") or "")
        try:
            dt = h["UTCDate"] + " " + h["UTCTime"]
            start = calendar.timegm(datetime.strptime(dt, "%Y.%m.%d %H:%M:%S").timetuple())
        except (KeyError,ValueError,OverflowError): start=0
    issues = []
    if not 0 < start < end:
        start = 0
        issues.append("clock")
    y = result(w.get("result"),b.get("result"))
    if y < 0 or h.get("Result") != ("1-0","1/2-1/2","0-1")[y]:
        issues.append("result")
    ctl = re.fullmatch(r"(\d+)(?:\+(\d+))?",str(g.get("time_control","")))
    base,inc = (int(ctl[1]),int(ctl[2] or 0)) if ctl else (0,0)
    if base < 1:
        issues.append("control")
    if str(h.get("White") or "").lower()!=wn or str(h.get("Black") or "").lower()!=bn:
        issues.append("identity")
    def rating(x):
        return int(x) if str(x).isdigit() and 0 < int(x) < 10000 else None
    row = (gid,wn,bn,start,end,base,inc,y,rating(w.get("rating")),rating(b.get("rating")),
           rating(h.get("WhiteElo")),rating(h.get("BlackElo")),int(g["rated"]),
           g.get("tournament","") or "",",".join(issues))
    return side,row

def index(root, dest, append=False, complete_only=True, finalize=True, cohort=None,
          is_core_player=True):
    if dest.exists() and not append:
        raise FileExistsError(dest)
    if not any(root.glob("*/index.json")):
        raise ValueError("no account index")
    archive_month_diffs = Counter()
    db = sqlite3.connect(dest)
    db.executescript("""
    CREATE TABLE IF NOT EXISTS games(g INTEGER PRIMARY KEY, wn TEXT, bn TEXT, start INT, finish INT,
      base INT, inc INT, yw INT, jw INT, jb INT, hw INT, hb INT, rated INT, tour TEXT,
      bad TEXT, conflict INT DEFAULT 0);
    CREATE TABLE IF NOT EXISTS owners(pid INT, g INT, side INT, PRIMARY KEY(pid,g)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS gaps(pid INT, ym TEXT, reason TEXT, PRIMARY KEY(pid,ym));
    CREATE TABLE IF NOT EXISTS spans(pid INTEGER PRIMARY KEY, lo TEXT, hi TEXT);
    CREATE TABLE IF NOT EXISTS players(
      pid INTEGER PRIMARY KEY,username TEXT,alias TEXT,player_uuid TEXT,
      original_username TEXT,canonical_username TEXT,source_event TEXT,cohort_batch TEXT,
      is_core_player INT,download_status TEXT,first_available_month TEXT,last_available_month TEXT,
      completed_month_count INT,failed_month_count INT,created_at TEXT,updated_at TEXT);
    CREATE TABLE IF NOT EXISTS archive_manifest(pid INT, ym TEXT, status TEXT, sha256 TEXT,
      game_count INT, error TEXT, PRIMARY KEY(pid,ym)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS archive_membership(pid INT, g INT, ym TEXT,
      PRIMARY KEY(pid,g,ym)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS pre(g INT, pid INT, me INT, opp INT, self_source_g INT,
      self_source_end INT, opp_source_g INT, opp_source_end INT, policy TEXT,
      PRIMARY KEY(g,pid,policy)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS blocked(g INTEGER PRIMARY KEY, reason TEXT);
    CREATE TABLE IF NOT EXISTS events(g INTEGER PRIMARY KEY, eid INT, split TEXT);
    """)
    player_columns={row[1] for row in db.execute("PRAGMA table_info(players)")}
    for name,kind in (("player_uuid","TEXT"),("original_username","TEXT"),
                      ("canonical_username","TEXT"),("source_event","TEXT"),
                      ("cohort_batch","TEXT"),("is_core_player","INT"),
                      ("download_status","TEXT"),("first_available_month","TEXT"),
                      ("last_available_month","TEXT"),("completed_month_count","INT"),
                      ("failed_month_count","INT"),("created_at","TEXT"),("updated_at","TEXT")):
        if name not in player_columns:
            db.execute(f"ALTER TABLE players ADD COLUMN {name} {kind}")
    cohort_sources={}
    if cohort:
        with open(cohort,encoding="utf-8-sig") as f:
            cohort_sources={r["username"].strip().lower():r.get("sources","")
                            for r in csv.DictReader(f)}
    db.executescript("""
    CREATE VIEW IF NOT EXISTS player_games AS
      SELECT o.pid AS player_id,o.g AS game_id,o.side,z.start,z.finish,z.base,z.inc,
             z.yw,z.jw,z.jb,z.rated,z.bad,z.conflict
      FROM owners o JOIN games z ON z.g=o.g;
    """)
    already = skipped_incomplete = 0
    for marker in sorted(root.glob("*/index.json")):
        info = json.loads(marker.read_text())
        pid = int(info["pid"])
        status = info.get("status","complete")
        if complete_only and status not in ("complete","complete_with_410"):
            skipped_incomplete += 1
            continue
        with db:
            months=info.get("months",{})
            completed=sum("sha256" in m or bool(m.get("permanent")) for m in months.values())
            failed=sum("error" in m for m in months.values())
            available=sorted(months)
            canonical=info["username"]
            alias=info.get("alias",canonical)
            source=info.get("sources") or cohort_sources.get(canonical.lower(),"")
            now=datetime.now(UTC).isoformat()
            db.execute("""INSERT INTO players
              (pid,username,alias,player_uuid,original_username,canonical_username,
               source_event,cohort_batch,is_core_player,download_status,first_available_month,
               last_available_month,completed_month_count,failed_month_count,created_at,updated_at)
              VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
              ON CONFLICT(pid) DO UPDATE SET
                username=excluded.username,alias=excluded.alias,
                player_uuid=excluded.player_uuid,original_username=excluded.original_username,
                canonical_username=excluded.canonical_username,
                source_event=CASE WHEN excluded.is_core_player=1 THEN excluded.source_event ELSE players.source_event END,
                cohort_batch=CASE WHEN excluded.is_core_player=1 THEN excluded.cohort_batch ELSE players.cohort_batch END,
                is_core_player=max(coalesce(players.is_core_player,0),excluded.is_core_player),
                download_status=excluded.download_status,
                first_available_month=excluded.first_available_month,
                last_available_month=excluded.last_available_month,
                completed_month_count=excluded.completed_month_count,
                failed_month_count=excluded.failed_month_count,updated_at=excluded.updated_at""",
              (pid,canonical,alias,f"chesscom:{pid}",alias,canonical,source,
               info.get("cohort_batch","seed42"),int(is_core_player),status,available[0] if available else None,
               available[-1] if available else None,completed,failed,info.get("created_at",now),
               info.get("retrieved",now)))
        existing_span=db.execute("SELECT 1 FROM spans WHERE pid=?",(pid,)).fetchone() is not None
        if existing_span: already+=1
        aliases = {info["username"],info["alias"]}
        with db:
            db.execute("INSERT OR IGNORE INTO spans VALUES (?,?,?)",(pid,info["lo"],info["hi"]))
            for ym, meta in sorted(info["months"].items()):
                mstatus = "permanent_410" if meta.get("permanent") else (
                    "error" if "error" in meta else "downloaded")
                previous=db.execute("SELECT sha256,status FROM archive_manifest WHERE pid=? AND ym=?",(pid,ym)).fetchone()
                if previous and previous[0]==meta.get("sha256") and previous[1]==mstatus:
                    continue
                try:
                    if "error" in meta:
                        raise ValueError(meta["error"])
                    b = (marker.parent/(ym+".json.gz")).read_bytes()
                    if digest(b) != meta.get("sha256"):
                        raise ValueError("hash or fetch failure")
                    games = json.loads(gzip.decompress(b))["games"]
                    if len(games)!=meta["games"]:
                        raise ValueError("row count")
                    for game in games:
                        if game.get("rules") is None or game.get("time_class") is None:
                            raise ValueError("unknown rules or time_class")
                        if game["rules"] != "chess" or game["time_class"] != "blitz":
                            continue
                        side,row = parse(game,aliases)
                        gid = row[0]
                        finish_month = datetime.fromtimestamp(row[4],UTC).strftime("%Y-%m")
                        if finish_month != ym:
                            archive_month_diffs[(ym,finish_month)] += 1
                        new = db.execute("INSERT OR IGNORE INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",row)
                        if not new.rowcount:
                            prev = db.execute("SELECT * FROM games WHERE g=?",(gid,)).fetchone()
                            if prev[:-1] != row:
                                db.execute("UPDATE games SET conflict=1 WHERE g=?",(gid,))
                        db.execute("INSERT OR IGNORE INTO owners VALUES (?,?,?)",(pid,gid,side))
                        db.execute("INSERT OR IGNORE INTO archive_membership VALUES (?,?,?)",(pid,gid,ym))
                    db.execute("INSERT OR REPLACE INTO archive_manifest VALUES (?,?,?,?,?,?)",
                               (pid,ym,"downloaded",meta.get("sha256"),meta.get("games"),None))
                    db.execute("DELETE FROM gaps WHERE pid=? AND ym=?",(pid,ym))
                except (KeyError,TypeError,ValueError,OSError,EOFError,OverflowError) as e:
                    db.execute("INSERT OR REPLACE INTO archive_manifest VALUES (?,?,?,?,?,?)",
                               (pid,ym,mstatus,meta.get("sha256"),meta.get("games"),str(e)))
                    db.execute("INSERT OR REPLACE INTO gaps VALUES (?,?,?)",(pid,ym,str(e)))
        db.commit()
    db.execute("CREATE INDEX IF NOT EXISTS sides ON owners(g,side)")
    db.execute("CREATE INDEX IF NOT EXISTS player_time ON owners(pid,g)")
    db.execute("CREATE INDEX IF NOT EXISTS rating_time ON games(finish,rated)")
    db.execute("CREATE INDEX IF NOT EXISTS games_start ON games(start,g)")
    if finalize:
        db.execute("""UPDATE games SET conflict=1 WHERE g IN
            (SELECT g FROM owners GROUP BY g,side HAVING count(*)>1)""")
    db.commit()
    for table in ("spans","games","owners","gaps"):
        print(table,db.execute("SELECT count(*) FROM "+table).fetchone()[0])
    print("issues",db.execute("SELECT bad,conflict,count(*) FROM games GROUP BY 1,2").fetchall())
    print("archive month differs from UTC finish",sum(archive_month_diffs.values()),sorted(archive_month_diffs.items()))
    print("accounts skipped as already indexed",already,"incomplete manifests skipped",skipped_incomplete)
    db.close()

def import_csv(db, table, path):
    formats = {
        "pre":["g","pid","me","opp","self_source_g","self_source_end",
               "opp_source_g","opp_source_end","policy"],
        "events":["g","eid","split"],
        "blocked":["g","reason"],
    }
    cols = formats[table]
    with open(path,encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != cols:
            raise ValueError(cols)
        for r in reader:
            vals = [r[c] if c in ("split","reason","policy") else int(r[c]) for c in cols]
            if table=="pre":
                g,pid,me,opp,self_g,self_end,opp_g,opp_end,policy=vals
                if g<=0 or pid<=0 or not (0<me<10000 and 0<opp<10000):
                    raise ValueError("bad rating")
                if policy not in ("mixed_rating_proxy_v1","lagged_both_v1","strict_pregame_v1"):
                    raise ValueError("bad rating policy")
                if self_g<=0 or self_end<=0 or opp_g<=0 or opp_end<=0:
                    raise ValueError("missing proxy source")
            if table=="events" and (vals[1]<=0 or vals[2] not in ("valid","test","seen")):
                raise ValueError("bad event")
            db.execute("INSERT INTO "+table+" VALUES ("+",".join("?"*len(cols))+")",vals)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--append",action="store_true")
    p.add_argument("--include-partial",action="store_true")
    p.add_argument("--finalize",action="store_true")
    p.add_argument("--cohort",type=Path)
    a = p.parse_args()
    index(a.root,a.dest,append=a.append,complete_only=not a.include_partial,
          finalize=a.finalize or not a.append,cohort=a.cohort)
