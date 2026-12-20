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
    h = header(g.get("pgn") or "")
    issues = []
    try:
        dt = h["UTCDate"] + " " + h["UTCTime"]
        start = calendar.timegm(datetime.strptime(dt, "%Y.%m.%d %H:%M:%S").timetuple())
        if not 0 < start < end:
            raise ValueError()
    except (KeyError,ValueError,OverflowError):
        start = 0
        issues.append("clock")
    y = result(w.get("result"),b.get("result"))
    if y < 0 or h.get("Result") != ("1-0","1/2-1/2","0-1")[y]:
        issues.append("result")
    ctl = re.fullmatch(r"(\d+)(?:\+(\d+))?",str(g.get("time_control","")))
    base,inc = (int(ctl[1]),int(ctl[2] or 0)) if ctl else (0,0)
    if base < 1:
        issues.append("control")
    if h.get("White","").lower()!=wn or h.get("Black","").lower()!=bn:
        issues.append("identity")
    def rating(x):
        return int(x) if str(x).isdigit() and 0 < int(x) < 10000 else None
    row = (gid,wn,bn,start,end,base,inc,y,rating(w.get("rating")),rating(b.get("rating")),
           rating(h.get("WhiteElo")),rating(h.get("BlackElo")),int(g["rated"]),
           g.get("tournament","") or "",",".join(issues))
    return side,row

def index(root, dest):
    if dest.exists():
        raise FileExistsError(dest)
    if not any(root.glob("*/index.json")):
        raise ValueError("no account index")
    archive_month_diffs = Counter()
    db = sqlite3.connect(dest)
    db.executescript("""
    CREATE TABLE games(g INTEGER PRIMARY KEY, wn TEXT, bn TEXT, start INT, finish INT,
      base INT, inc INT, yw INT, jw INT, jb INT, hw INT, hb INT, rated INT, tour TEXT,
      bad TEXT, conflict INT DEFAULT 0);
    CREATE TABLE owners(pid INT, g INT, side INT, PRIMARY KEY(pid,g)) WITHOUT ROWID;
    CREATE TABLE gaps(pid INT, ym TEXT, reason TEXT, PRIMARY KEY(pid,ym));
    CREATE TABLE spans(pid INTEGER PRIMARY KEY, lo TEXT, hi TEXT);
    CREATE TABLE pre(g INTEGER PRIMARY KEY, rw INT, rb INT);
    CREATE TABLE blocked(g INTEGER PRIMARY KEY, reason TEXT);
    CREATE TABLE events(g INTEGER PRIMARY KEY, eid INT, split TEXT);
    """)
    for marker in sorted(root.glob("*/index.json")):
        info = json.loads(marker.read_text())
        pid = int(info["pid"])
        aliases = {info["username"],info["alias"]}
        db.execute("INSERT INTO spans VALUES (?,?,?)",(pid,info["lo"],info["hi"]))
        for ym, meta in sorted(info["months"].items()):
            try:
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
            except (KeyError,TypeError,ValueError,OSError,EOFError,OverflowError) as e:
                db.execute("INSERT INTO gaps VALUES (?,?,?)",(pid,ym,str(e)))
        db.commit()
    db.execute("CREATE INDEX sides ON owners(g,side)")
    db.execute("""UPDATE games SET conflict=1 WHERE g IN
        (SELECT g FROM owners GROUP BY g,side HAVING count(*)>1)""")
    db.commit()
    for table in ("spans","games","owners","gaps"):
        print(table,db.execute("SELECT count(*) FROM "+table).fetchone()[0])
    print("issues",db.execute("SELECT bad,conflict,count(*) FROM games GROUP BY 1,2").fetchall())
    print("archive month differs from UTC finish",sum(archive_month_diffs.values()),sorted(archive_month_diffs.items()))
    db.close()

def import_csv(db, table, path):
    formats = {"pre": ["g","rw","rb"], "events":["g","eid","split"],"blocked":["g","reason"]}
    cols = formats[table]
    with open(path,encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != cols:
            raise ValueError(cols)
        for r in reader:
            vals = [r[c] if c in ("split","reason") else int(r[c]) for c in cols]
            if table=="pre" and not all(0<x<10000 for x in vals[1:]):
                raise ValueError("bad rating")
            if table=="events" and (vals[1]<=0 or vals[2] not in ("valid","test","seen")):
                raise ValueError("bad event")
            db.execute("INSERT INTO "+table+" VALUES ("+",".join("?"*len(cols))+")",vals)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("dest",type=Path)
    a = p.parse_args()
    index(a.root,a.dest)
