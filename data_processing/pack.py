"""Create lagged-blitz-v1 records from a frozen index and per-view rating proxies."""
import argparse, collections, hashlib, json, sqlite3
from pathlib import Path
import numpy as np
from data_processing.index_games import stamp, import_csv

ROW = np.dtype([("g","<i8"),("pid","<i8"),("side","<i4"),("y","<i4"),
                ("r","<i4"),("t","<i8"),("eid","<i8"),("hist","<i8",(15,)),
                ("x","<f4",(16,7))])
PRE, LO, VAL, CUT, END = map(stamp,["2024-01","2025-01","2025-11","2026-01","2027-01"])
POLICIES = ("mixed_rating_proxy_v1","lagged_both_v1","strict_pregame_v1")

def readbin(f):
    f = Path(f)
    if not f.stat().st_size or f.stat().st_size % ROW.itemsize:
        raise ValueError("empty or damaged "+str(f))
    return np.memmap(f,dtype=ROW,mode="r")

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def pack(a):
    if a.rating_policy not in POLICIES:
        raise ValueError("unknown rating policy")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.mkdir(parents=True)
    db=sqlite3.connect(Path(a.db).resolve().as_uri()+"?mode=ro",uri=True)
    for tab in ("events","blocked"):
        ddl=db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?",(tab,)).fetchone()
        if not ddl:
            raise ValueError("missing table "+tab)
        db.execute(ddl[0].replace("CREATE TABLE","CREATE TEMP TABLE",1))
    if a.pre:
        ddl=db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='pre'").fetchone()
        if not ddl:
            raise ValueError("missing table pre")
        db.execute(ddl[0].replace("CREATE TABLE","CREATE TEMP TABLE",1))
        import_csv(db,"pre",a.pre)
    if a.events:
        import_csv(db,"events",a.events)
        if db.execute("SELECT eid FROM events GROUP BY eid HAVING count(DISTINCT split)>1").fetchone():
            raise ValueError("event crosses splits")
    if a.blocked:
        import_csv(db,"blocked",a.blocked)
    names=("valid","test","seen","review") if a.events else (
        ("train","blitz") if a.target_split=="both" else
        (("train",) if a.target_split in ("train","development","full2024_2025") else ("valid",)))
    streams={n:open(a.out/(n+".bin"),"wb") for n in names}
    stats=collections.Counter()
    sql="""SELECT z.g,o.side,z.start,z.finish,z.base,z.inc,z.yw,z.jw,z.jb,
             z.bad,z.conflict,k.g,e.eid,e.split,p.me,p.opp,p.self_source_g,
             p.self_source_end,p.opp_source_g,p.opp_source_end,p.policy,z.tour
             FROM owners o JOIN games z ON o.g=z.g
             LEFT JOIN blocked k ON k.g=z.g
             LEFT JOIN events e ON e.g=z.g
             LEFT JOIN pre p ON p.g=z.g AND p.pid=o.pid AND p.policy=?
             WHERE o.pid=? ORDER BY z.finish,z.g"""
    include_noncore=bool(getattr(a,"include_noncore",False))
    exclude_tournaments=bool(getattr(a,"exclude_tournaments",False))
    player_scope=("" if a.events or include_noncore else "WHERE coalesce(p.is_core_player,1)=1")
    scope_sql=("SELECT s.pid,s.lo,s.hi FROM spans s LEFT JOIN players p ON p.pid=s.pid "+
               player_scope+" ORDER BY s.pid")
    for pid,lo,hi in db.execute(scope_sql):
        if not a.events and not include_noncore and (stamp(lo)>LO or stamp(hi)<CUT):
            raise ValueError(("core coverage dates",pid,lo,hi))
        holes=[]
        for (ym,) in db.execute("SELECT ym FROM gaps WHERE pid=?",(pid,)):
            year,month=map(int,ym.split("-"))
            start=stamp(ym)
            nxt=f"{year+int(month==12):04d}-{month%12+1:02d}"
            finish=stamp(nxt)
            # The platform can bucket a game in the adjacent UTC month. Expand
            # a known archive gap by one day on either edge, and block windows.
            holes.append((max(0,start-86400),finish+86400))
        h=collections.deque(maxlen=15)
        rows=list(db.execute(sql,(a.rating_policy,pid)))
        ties=collections.Counter(r[3] for r in rows)
        prev=stamp(lo)-1
        for (g,side,t,end,base,inc,yw,jw,jb,bad,conflict,blocked,eid,split,
             me_pre,opp_pre,self_source_g,self_source_end,opp_source_g,opp_source_end,policy,tour) in rows:
            stats["owner_rows"]+=1
            if any(prev < b and end >= s for s,b in holes):
                h.clear()
                stats["gap_resets"]+=1
            invalid_month=any(s<=end<b for s,b in holes)
            overlap=t<=prev
            prev=end
            if invalid_month or bad or conflict or blocked is not None or ties[end]>1:
                stats["invalid"]+=1
                h.clear()
                continue
            if not (jw and jb):
                stats["missing_history_post_rating"]+=1
                h.clear()
                continue
            if overlap:
                stats["touch_or_overlap"]+=1
                h.clear()
            me_post,opp_post,y=(jb,jw,2-yw) if side else (jw,jb,yw)
            q_post=np.array([me_post-opp_post,(me_post+opp_post)/2,0,0,0,base,inc],dtype=np.float32)
            dest=None
            if a.events and eid is not None:
                ok=(split=="valid" and VAL<=t<=end<CUT) or (
                    split in ("test","seen","review") and CUT<=t<=end<END)
                if not ok:
                    raise ValueError(("bad event date",eid,g))
                dest=split
            elif not a.events:
                if a.target_split in ("both","train") and LO<=t<=end<VAL:
                    dest="train"
                elif a.target_split=="development" and PRE<=t<=end<VAL:
                    dest="train"
                elif a.target_split in ("both","validation") and VAL<=t<=end<CUT:
                    dest="blitz" if a.target_split=="both" else "valid"
                elif a.target_split=="full2024_2025" and PRE<=t<=end<CUT:
                    dest="train"
            if exclude_tournaments and str(tour or "").strip():
                dest=None
            if dest is not None:
                if len(h)<15:
                    stats[dest+"_short"]+=1
                elif me_pre is None or opp_pre is None:
                    stats[dest+"_no_proxy"]+=1
                else:
                    if policy!=a.rating_policy:
                        raise RuntimeError(("policy join mismatch",policy,a.rating_policy,g,pid))
                    if not (0<me_pre<10000 and 0<opp_pre<10000):
                        raise RuntimeError(("invalid proxy value",g,pid,me_pre,opp_pre))
                    if self_source_g==g or self_source_end>=t:
                        raise RuntimeError(("self proxy leaks target",g,pid,self_source_g,self_source_end,t))
                    if policy=="mixed_rating_proxy_v1":
                        if opp_source_g!=g or opp_source_end!=end:
                            raise RuntimeError(("mixed opponent proxy source",g,opp_source_g,opp_source_end,end))
                    elif opp_source_g==g or opp_source_end>=t:
                        raise RuntimeError(("opponent proxy leaks target",g,opp_source_g,opp_source_end,t))
                    if not (h[-1][1]<t and len(set([g]+[r[0] for r in h]))==16):
                        raise RuntimeError(("bad window",pid,g))
                    q_target=np.array([me_pre-opp_pre,(me_pre+opp_pre)/2,0,0,0,base,inc],dtype=np.float32)
                    record=np.empty(1,dtype=ROW)
                    record[0]=(g,pid,side,y,me_pre,t,eid or 0,
                               [r[0] for r in h],[r[2] for r in h]+[q_target])
                    streams[dest].write(record.tobytes())
                    stats[dest]+=1
                    if me_pre>=2300:
                        stats[dest+"_high"]+=1
            past=q_post.copy()
            past[2+y]=1.0
            h.append((g,end,past))
    for f in streams.values():
        f.close()
    print(stats)
    if a.events:
        print("event targets",db.execute("SELECT split,count(*) FROM events GROUP BY split").fetchall())
    db.close()
    (a.out/"counts.json").write_text(json.dumps(stats,indent=2))
    (a.out/"pack.json").write_text(json.dumps({
        "dataset_version":"blitz_wdl_v2",
        "rating_policy":a.rating_policy,
        "target_split":a.target_split,
        "include_noncore":include_noncore,
        "exclude_tournaments":exclude_tournaments,
        "pre_sha256":sha256(a.pre) if a.pre else None,
        "db":str(a.db),
    },indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("db")
    p.add_argument("out",type=Path)
    p.add_argument("--pre")
    p.add_argument("--rating-policy",choices=POLICIES,required=True)
    p.add_argument("--target-split",choices=("both","train","development","validation","full2024_2025"),default="both")
    p.add_argument("--events")
    p.add_argument("--blocked")
    p.add_argument("--include-noncore",action="store_true",
        help="include non-core indexed players when generating historical target windows")
    p.add_argument("--exclude-tournaments",action="store_true",
        help="exclude targets with a tournament marker while keeping them as history")
    pack(p.parse_args())
