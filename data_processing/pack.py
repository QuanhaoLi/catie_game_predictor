"""Export fixed-size records from a read-only index plus a reviewed rating source."""
import argparse, collections, json, sqlite3
from pathlib import Path
import numpy as np
from data_processing.index_games import stamp, import_csv

ROW = np.dtype([("g","<i8"),("pid","<i8"),("side","<i4"),("y","<i4"),
                ("r","<i4"),("t","<i8"),("eid","<i8"),("hist","<i8",(15,)),
                ("x","<f4",(16,7))])
LO, VAL, CUT, END = map(stamp,["2025-01","2025-11","2026-01","2027-01"])

def readbin(f):
    f = Path(f)
    if not f.stat().st_size or f.stat().st_size % ROW.itemsize:
        raise ValueError("empty or damaged "+str(f))
    return np.memmap(f,dtype=ROW,mode="r")

def pack(a):
    a.out.mkdir(parents=True,exist_ok=False)
    # TEMP tables shadow the empty templates, leaving the input DB untouched.
    db = sqlite3.connect(Path(a.db).resolve().as_uri()+"?mode=ro",uri=True)
    for tab in ("pre","events","blocked"):
        ddl = db.execute("SELECT sql FROM sqlite_master WHERE name=?",(tab,)).fetchone()[0]
        db.execute(ddl.replace("CREATE TABLE","CREATE TEMP TABLE",1))
        if getattr(a,tab,None):
            import_csv(db,tab,getattr(a,tab))
    if a.events and db.execute("SELECT eid FROM events GROUP BY eid HAVING count(DISTINCT split)>1").fetchone():
        raise ValueError("event crosses splits")
    names = ("valid","test","seen") if a.events else ("train","blitz")
    streams = {n:open(a.out/(n+".bin"),"wb") for n in names}
    stats = collections.Counter()
    rating = "z.hw,z.hb" if a.verified_headers else "p.rw,p.rb"
    sql = f"""SELECT z.g,o.side,z.start,z.finish,z.base,z.inc,z.yw,{rating},
             z.bad,z.conflict,k.g,e.eid,e.split
             FROM owners o JOIN games z ON o.g=z.g
             LEFT JOIN pre p ON p.g=z.g LEFT JOIN blocked k ON k.g=z.g
             LEFT JOIN events e ON e.g=z.g WHERE o.pid=? ORDER BY z.finish,z.g"""
    for pid,lo,hi in db.execute("SELECT * FROM spans ORDER BY pid"):
        if not a.events and (stamp(lo)>LO or stamp(hi)!=CUT):
            raise ValueError("core coverage dates")
        holes = []
        for (ym,) in db.execute("SELECT ym FROM gaps WHERE pid=?",(pid,)):
            year,month = map(int,ym.split("-"))
            nxt = f"{year+int(month==12):04d}-{month%12+1:02d}"
            holes.append((stamp(ym),stamp(nxt)))
        h = collections.deque(maxlen=15)
        rows = list(db.execute(sql,(pid,)))
        ties = collections.Counter(r[3] for r in rows)
        prev = stamp(lo)-1
        for g,side,t,end,base,inc,yw,rw,rb,bad,conflict,blocked,eid,split in rows:
            stats["owner_rows"] += 1
            if any(prev < b and end >= s for s,b in holes):
                h.clear()
            invalid_month = any(s<=end<b for s,b in holes)
            overlap = t <= prev
            prev = end
            if invalid_month or bad or conflict or blocked is not None or ties[end]>1:
                stats["invalid"] += 1
                h.clear()
                continue
            if not (rw and rb):
                stats["no_pre"] += 1
                h.clear()
                continue
            if overlap:
                stats["touch_or_overlap"] += 1
                h.clear()
            me,opp,y = (rb,rw,2-yw) if side else (rw,rb,yw)
            q = np.array([me-opp,(me+opp)/2,0,0,0,base,inc],dtype=np.float32)
            dest = None
            if a.events and eid is not None:
                ok = (split=="valid" and VAL<=t<=end<CUT) or (
                    split in ("test","seen") and CUT<=t<=end<END)
                if not ok:
                    raise ValueError(("bad event date",eid,g))
                dest = split
            if not a.events:
                if LO<=t<=end<VAL:
                    dest = "train"
                elif VAL<=t<=end<CUT:
                    dest = "blitz"
            if dest is not None and len(h)==15:
                if not (h[-1][1]<t and len(set([g]+[r[0] for r in h]))==16):
                    raise RuntimeError(("bad window",pid,g))
                record = np.empty(1,dtype=ROW)
                record[0] = (g,pid,side,y,me,t,eid or 0,
                             [r[0] for r in h],[r[2] for r in h]+[q])
                streams[dest].write(record.tobytes())
                stats[dest] += 1
                if me>=2300:
                    stats[dest+"_high"] += 1
            elif dest:
                stats[dest+"_short"] += 1
            past = q.copy()
            past[2+y] = 1.0
            h.append((g,end,past))
    for f in streams.values():
        f.close()
    print(stats)
    if a.events:
        print("event targets",db.execute("SELECT split,count(*) FROM events GROUP BY split").fetchall())
    db.close()
    (a.out/"counts.json").write_text(json.dumps(stats,indent=2))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("out",type=Path)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--verified-headers",action="store_true")
    m.add_argument("--pre")
    p.add_argument("--events")
    p.add_argument("--blocked")
    pack(p.parse_args())
