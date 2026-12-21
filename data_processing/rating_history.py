"""Build post-game rating history, approved proxy rows, and audit queues."""
import argparse
import array
import collections
import csv
import json
import sqlite3
import numpy as np
from datetime import datetime, timezone
from pathlib import Path

POLICIES = ("mixed_rating_proxy_v1", "lagged_both_v1", "strict_pregame_v1")
UTC = timezone.utc

def stamp(value):
    return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())

def ensure_tables(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS pre(
      g INT,pid INT,me INT,opp INT,self_source_g INT,self_source_end INT,
      opp_source_g INT,opp_source_end INT,policy TEXT,
      PRIMARY KEY(g,pid,policy)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS rating_history(
      player_id INT, game_id INT, start INT, finish INT, rating_post INT,
      rated INT, source TEXT, PRIMARY KEY(player_id,game_id)) WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS rating_history_time
      ON rating_history(player_id,finish,game_id);
    CREATE TABLE IF NOT EXISTS dataset_samples(
      g INT, pid INT, policy TEXT, status TEXT, reason TEXT,
      self_source_g INT, self_source_end INT, opp_source_g INT, opp_source_end INT,
      me INT, opp INT, PRIMARY KEY(g,pid,policy)) WITHOUT ROWID;
    CREATE INDEX IF NOT EXISTS dataset_samples_status
      ON dataset_samples(policy,status,g);
    CREATE TABLE IF NOT EXISTS missing_opponent_ratings(
      g INT, pid INT, opponent_username TEXT, target_start INT, policy TEXT,
      status TEXT, reason TEXT, PRIMARY KEY(g,pid,policy)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS download_queue(
      player_id INT, username TEXT, year INT, month INT, status TEXT,
      retry_count INT DEFAULT 0, error TEXT, updated_at TEXT,
      PRIMARY KEY(username,year,month)) WITHOUT ROWID;
    """)

def build_history(db_path):
    db=sqlite3.connect(db_path)
    ensure_tables(db)
    db.execute("""INSERT OR REPLACE INTO rating_history
      (player_id,game_id,start,finish,rating_post,rated,source)
      SELECT o.pid,z.g,z.start,z.finish,
        CASE WHEN o.side=0 THEN z.jw ELSE z.jb END,z.rated,'candidate_archive'
      FROM owners o JOIN games z ON z.g=o.g
      WHERE z.rated=1 AND z.start>0 AND z.finish>z.start AND z.conflict=0
        AND instr(z.bad,'clock')=0 AND instr(z.bad,'identity')=0
        AND (CASE WHEN o.side=0 THEN z.jw ELSE z.jb END) BETWEEN 1 AND 9999""")
    db.commit()
    counts=db.execute("SELECT count(*),count(DISTINCT player_id) FROM rating_history").fetchone()
    db.close()
    print("rating_history",counts[0],"players",counts[1])
    return counts

def latest_rated(db,pid,target_start):
    rows=db.execute("""SELECT game_id,finish,rating_post FROM rating_history
       WHERE player_id=? AND finish<? ORDER BY finish DESC,game_id DESC LIMIT 2""",
       (pid,target_start)).fetchall()
    if not rows:
        return None,"missing_self_rating"
    if len(rows)>1 and rows[0][1]==rows[1][1]:
        return None,"ambiguous_self_rating_time"
    return rows[0],None

def candidate_name_map(db):
    mapping={}
    for pid,username,alias in db.execute("SELECT pid,username,alias FROM players"):
        for name in (username,alias):
            if name:
                key=name.strip().lower()
                if key not in mapping:
                    mapping[key]=pid
                elif mapping[key]!=pid:
                    mapping[key]=None
    return mapping

def build_proxy(db_path,policy,start,end,events=None,commit_every=10000):
    if policy not in POLICIES:
        raise ValueError("unknown rating policy "+policy)
    if policy=="strict_pregame_v1":
        raise ValueError("strict_pregame_v1 requires an independent pre-game rating import")
    lo,hi=stamp(start),stamp(end)
    db=sqlite3.connect(db_path)
    ensure_tables(db)
    event_splits={}
    if events:
        with open(events,encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if r["split"] in ("valid","test","seen","review"):
                    event_splits[int(r["g"])]=r["split"]
        if not event_splits:
            raise ValueError("event list has no target IDs")
    if event_splits:
        db.execute("CREATE TEMP TABLE selected_events(g INTEGER PRIMARY KEY,split TEXT)")
        db.executemany("INSERT INTO selected_events VALUES (?,?)",event_splits.items())
        target_filter=" AND z.g IN (SELECT g FROM selected_events)"
    else:
        target_filter=""
    db.execute("DELETE FROM pre WHERE policy=? AND g IN (SELECT g FROM games WHERE start>=? AND start<?)",
               (policy,lo,hi))
    db.execute("DELETE FROM dataset_samples WHERE policy=? AND g IN (SELECT g FROM games WHERE start>=? AND start<?)",
               (policy,lo,hi))
    db.execute("DELETE FROM missing_opponent_ratings WHERE policy=? AND target_start>=? AND target_start<?",
               (policy,lo,hi))
    names=candidate_name_map(db) if policy!="mixed_rating_proxy_v1" else {}
    sql=f"""SELECT z.g,o.pid,o.side,z.start,z.finish,z.yw,z.jw,z.jb,z.wn,z.bn,
        r.game_id,r.finish,r.rating_post
        FROM owners o JOIN games z ON z.g=o.g
        LEFT JOIN rating_history r ON r.player_id=o.pid AND r.game_id=(
          SELECT x.game_id FROM rating_history x
          WHERE x.player_id=o.pid AND x.finish<z.start
          ORDER BY x.finish DESC,x.game_id DESC LIMIT 1)
        AND NOT EXISTS (SELECT 1 FROM rating_history x2
          WHERE x2.player_id=o.pid AND x2.finish=r.finish AND x2.game_id<>r.game_id)
        WHERE z.start>=? AND z.start<? AND z.finish<? AND z.start>0
          AND z.finish>z.start AND z.bad='' AND z.conflict=0 AND z.yw IN (0,1,2)
          {target_filter}
        ORDER BY z.start,z.g,o.pid"""
    params=(lo,hi,hi)
    counts=collections.Counter()
    cur=db.execute(sql,params)
    batch=[]
    missing=[]
    for row in cur:
        g,pid,side,t,target_finish,yw,jw,jb,wn,bn,self_g,self_end,me=row
        counts["candidate_views"]+=1
        reason=None
        opp_username=(bn if side==0 else wn)
        if self_g is None or self_end is None or me is None:
            reason="missing_self_rating"
        elif not (1<=int(me)<=9999):
            reason="invalid_self_rating"
        if reason:
            batch.append((g,pid,policy,"rejected",reason,self_g,self_end,None,None,None,None))
            counts[reason]+=1
        elif policy=="mixed_rating_proxy_v1":
            opp=int(jb if side==0 else jw) if (jb if side==0 else jw) is not None else 0
            if not 1<=opp<=9999:
                reason="missing_opponent_post_rating"
                batch.append((g,pid,policy,"rejected",reason,self_g,self_end,g,target_finish,me,opp or None))
                counts[reason]+=1
            else:
                batch.append((g,pid,policy,"ready",None,self_g,self_end,g,target_finish,int(me),opp))
                counts["ready"]+=1
        else:
            opponent_pid=names.get((opp_username or "").strip().lower())
            if opponent_pid is None:
                reason="opponent_not_in_core_cohort"
                batch.append((g,pid,policy,"rejected",reason,self_g,self_end,None,None,int(me),None))
                missing.append((g,pid,opp_username,t,policy,"queued",reason))
                dt=datetime.fromtimestamp(t,UTC)
                db.execute("""INSERT OR IGNORE INTO download_queue
                  (player_id,username,year,month,status,retry_count,error,updated_at)
                  VALUES (NULL,?,?,?,?,0,?,?)""",
                  (opp_username,dt.year,dt.month,"queued",reason,datetime.now(UTC).isoformat()))
                counts[reason]+=1
            else:
                opp_row,opp_reason=latest_rated(db,opponent_pid,t)
                if opp_row is None:
                    reason="missing_opponent_rating" if opp_reason=="missing_self_rating" else opp_reason
                    batch.append((g,pid,policy,"rejected",reason,self_g,self_end,None,None,int(me),None))
                    missing.append((g,pid,opp_username,t,policy,"queued",reason))
                    dt=datetime.fromtimestamp(t,UTC)
                    db.execute("""INSERT OR IGNORE INTO download_queue
                      (player_id,username,year,month,status,retry_count,error,updated_at)
                      VALUES (?,?,?,?,?,0,?,?)""",
                      (opponent_pid,opp_username,dt.year,dt.month,"queued",reason,datetime.now(UTC).isoformat()))
                    counts[reason]+=1
                else:
                    opp_g,opp_end,opp=int(opp_row[0]),int(opp_row[1]),int(opp_row[2])
                    if opp_end>=t:
                        raise RuntimeError(("future opponent rating",g,opp_g,opp_end,t))
                    batch.append((g,pid,policy,"ready",None,self_g,self_end,opp_g,opp_end,int(me),opp))
                    counts["ready"]+=1
        if len(batch)>=commit_every:
            db.executemany("INSERT OR REPLACE INTO dataset_samples VALUES (?,?,?,?,?,?,?,?,?,?,?)",batch)
            batch.clear(); db.commit()
        if missing and len(missing)>=commit_every:
            db.executemany("INSERT OR REPLACE INTO missing_opponent_ratings VALUES (?,?,?,?,?,?,?)",missing)
            missing.clear(); db.commit()
    if batch:
        db.executemany("INSERT OR REPLACE INTO dataset_samples VALUES (?,?,?,?,?,?,?,?,?,?,?)",batch)
    if missing:
        db.executemany("INSERT OR REPLACE INTO missing_opponent_ratings VALUES (?,?,?,?,?,?,?)",missing)
    db.commit()
    db.execute("""INSERT OR REPLACE INTO pre
      SELECT g,pid,me,opp,self_source_g,self_source_end,opp_source_g,opp_source_end,policy
      FROM dataset_samples WHERE policy=? AND status='ready'""",(policy,))
    db.commit()
    counts["pre_rows_total"]=db.execute("SELECT count(*) FROM pre WHERE policy=?",(policy,)).fetchone()[0]
    counts["missing_opponent_queue_total"]=db.execute(
        "SELECT count(*) FROM missing_opponent_ratings WHERE policy=?",(policy,)).fetchone()[0]
    db.close()
    print(policy,"range",start,end,dict(counts))
    return counts

def audit_proxy_error(db_path,start,end,out_dir):
    """Compare approved mixed ratings with available lagged-both proxies."""
    lo,hi=stamp(start),stamp(end)
    db=sqlite3.connect(db_path)
    query="""SELECT m.g,m.pid,m.me,m.opp,l.me,l.opp,z.yw,o.side
      FROM dataset_samples m JOIN dataset_samples l ON l.g=m.g AND l.pid=m.pid
      JOIN games z ON z.g=m.g JOIN owners o ON o.g=m.g AND o.pid=m.pid
      WHERE m.policy='mixed_rating_proxy_v1' AND l.policy='lagged_both_v1'
        AND m.status='ready' AND l.status='ready' AND z.start>=? AND z.start<?
      ORDER BY z.start,m.g,m.pid"""
    diffs=array.array("d"); means=array.array("d")
    groups=collections.defaultdict(lambda:[0,0.0,0.0,0.0])
    def add(key,x):
        g=groups[key]; g[0]+=1; g[1]+=x; g[2]+=abs(x); g[3]+=x*x
    cursor=db.execute(query,(lo,hi)); count=0
    while True:
        batch=cursor.fetchmany(50000)
        if not batch: break
        for g,pid,mme,mop,lme,lop,yw,side in batch:
            if mme!=lme: raise ValueError(("self proxy differs between policies",g,pid,mme,lme))
            result=int(yw if side==0 else 2-yw)
            de=float(lop-mop)
            me=float((mop-lop)/2)
            diffs.append(de); means.append(me); count+=1
            add(("result",("win","draw","loss")[result]),de)
            add(("elo",rating_bucket(lme)),de)
            add(("abs_elo_diff",diff_bucket(abs(lme-lop))),de)
    db.close()
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    da=np.frombuffer(diffs,dtype=np.float64); ma=np.frombuffer(means,dtype=np.float64)
    def summary(v):
        if not len(v): return {"count":0}
        av=np.abs(v)
        return {"count":int(len(v)),"mean_signed_error":float(v.mean()),"mae":float(av.mean()),
            "rmse":float(np.sqrt(np.mean(v*v))),"median_absolute_error":float(np.quantile(av,.5)),
            "p90_absolute_error":float(np.quantile(av,.9)),"p95_absolute_error":float(np.quantile(av,.95)),
            "p99_absolute_error":float(np.quantile(av,.99)),"max_absolute_error":float(av.max())}
    result={"window":{"start":start,"end_exclusive":end},"available_candidate_views":count,
        "elo_diff_error":summary(da),"elo_mean_error":summary(ma),
        "grouped_elo_diff_error":{},
        "interpretation":"Compares the approved target-opponent postgame proxy with a candidate-history lagged rating. It is not an estimate against verified true pregame ratings.",
        "selection_note":"The paired subset favors active players and opponents represented by the core cohort."}
    for key,(n,signed,absolute,squares) in sorted(groups.items()):
        bucket,group=key
        result["grouped_elo_diff_error"].setdefault(bucket,{})[group]={"count":n,
            "mean_signed_error":signed/n,"mae":absolute/n,"rmse":(squares/n)**.5}
    (out/"rating-proxy-audit.json").write_text(json.dumps(result,indent=2)+"\n")
    with (out/"rating-proxy-audit.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(("group_type","group","count","mean_signed_error","mae","rmse"))
        for key,(n,signed,absolute,squares) in sorted(groups.items()):
            writer.writerow((*key,n,signed/n,absolute/n,(squares/n)**.5))
    print("rating proxy audit paired views",count,"path",out,flush=True)
    return result

def rating_bucket(rating):
    edges=(0,1000,1500,1800,2000,2200,2300,2400,2500,2600,2700,2800,2900,3000,10000)
    for lo,hi in zip(edges,edges[1:]):
        if lo<=rating<hi: return f"[{lo},{hi})"
    return "unknown"

def diff_bucket(value):
    edges=(0,50,100,200,400,800,10000)
    for lo,hi in zip(edges,edges[1:]):
        if lo<=value<hi: return f"[{lo},{hi})"
    return "unknown"

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="command",required=True)
    h=sub.add_parser("build-history")
    h.add_argument("db",type=Path)
    b=sub.add_parser("build-proxy")
    b.add_argument("db",type=Path)
    b.add_argument("--policy",choices=POLICIES,required=True)
    b.add_argument("--start",required=True)
    b.add_argument("--end",required=True)
    b.add_argument("--events")
    a=p.parse_args()
    if a.command=="build-history":
        build_history(a.db)
    else:
        build_proxy(a.db,a.policy,a.start,a.end,a.events)

if __name__=="__main__":
    main()
