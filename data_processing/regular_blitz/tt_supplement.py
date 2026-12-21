"""Fetch only the pre-event rating history needed by 2025 TT validation targets."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlparse

from data_processing import collect
from data_processing.rating_history import ensure_tables

UTC=timezone.utc

def game_id(game):
    match=re.search(r"/(?:game/live|live/game)/(\d+)/?$",urlparse(game.get("url","")).path)
    return int(match.group(1)) if match else None

def game_start(game):
    if game.get("pgn_start") is not None:
        try: return int(game["pgn_start"])
        except (TypeError,ValueError): return 0
    pgn=game.get("pgn") or ""
    date=re.search(r'^\[UTCDate "([0-9.]+)"\]',pgn,re.M)
    clock=re.search(r'^\[UTCTime "([0-9:]+)"\]',pgn,re.M)
    if not date or not clock: return 0
    try: return int(datetime.strptime(date.group(1)+" "+clock.group(1),"%Y.%m.%d %H:%M:%S").replace(tzinfo=UTC).timestamp())
    except ValueError: return 0

def own_post_rating(game,usernames):
    if isinstance(usernames,str): usernames={usernames}
    w,b=game.get("white",{}),game.get("black",{})
    wn=str(w.get("username","")).lower(); bn=str(b.get("username","")).lower()
    if wn in usernames: value=w.get("rating")
    elif bn in usernames: value=b.get("rating")
    else: return None
    try: value=int(value)
    except (TypeError,ValueError): return None
    return value if 1<=value<=9999 else None

def cache_month(root,pid,ym,doc):
    home=Path(root)/str(pid); home.mkdir(parents=True,exist_ok=True)
    path=home/(ym+".json.gz")
    compact,api_games=collect._compact_document(doc)
    blob=gzip.compress(json.dumps(compact,separators=(",",":"),ensure_ascii=False).encode(),
                       compresslevel=1,mtime=0)
    collect.atomic(path,blob)
    return path,{"sha256":hashlib.sha256(blob).hexdigest(),"games":len(compact["games"]),
                 "api_games":api_games,"schema":"compact_game_v2"},compact

def read_or_download_month(root,pid,ym,url,manifest):
    home=Path(root)/str(pid); path=home/(ym+".json.gz")
    meta=manifest.setdefault("months",{}).get(ym,{})
    if meta.get("permanent"):
        return None,"permanent_410"
    if path.exists():
        blob=path.read_bytes()
        try:
            stored=json.loads(gzip.decompress(blob))
            intact=not meta.get("sha256") or hashlib.sha256(blob).hexdigest()==meta.get("sha256")
            if intact and stored.get("schema")=="compact_game_v2" and isinstance(stored.get("games"),list):
                if not meta.get("sha256"):
                    manifest.setdefault("months",{})[ym]={"sha256":hashlib.sha256(blob).hexdigest(),
                        "games":len(stored["games"]),"schema":"compact_game_v2","recovered":True}
                    collect.atomic(home/"index.json",json.dumps(manifest,indent=2).encode())
                return stored,"reused" if meta.get("sha256") else "recovered"
            if intact and isinstance(stored.get("games"),list):
                path,compacted,stored=cache_month(root,pid,ym,stored)
                manifest.setdefault("months",{})[ym]={**compacted,"converted":True}
                collect.atomic(home/"index.json",json.dumps(manifest,indent=2).encode())
                return stored,"recovered"
        except (ValueError,KeyError,TypeError,EOFError):
            pass
        manifest.setdefault("months",{})[ym]={"error":"cached archive hash mismatch or invalid JSON","terminal":True}
        collect.atomic(home/"index.json",json.dumps(manifest,indent=2).encode())
        return None,"hash_mismatch"
    try:
        doc=collect.get(url)
        if not isinstance(doc.get("games"),list): raise ValueError("missing games array")
        path,meta,doc=cache_month(root,pid,ym,doc)
        manifest.setdefault("months",{})[ym]=meta
        manifest["retrieved_at"]=datetime.now(UTC).isoformat()
        collect.atomic(home/"index.json",json.dumps(manifest,indent=2).encode())
        return doc,"downloaded"
    except collect.GoneError as exc:
        manifest.setdefault("months",{})[ym]={"error":str(exc),"permanent":True}
        manifest["retrieved_at"]=datetime.now(UTC).isoformat()
        collect.atomic(home/"index.json",json.dumps(manifest,indent=2).encode())
        return None,"permanent_410"

def targets_for(db,events_path):
    with open(events_path,encoding="utf-8-sig") as f:
        ids={int(row["g"]) for row in csv.DictReader(f)}
    targets={}
    for g,pid,side,start,wn,bn in db.execute("""SELECT z.g,o.pid,o.side,z.start,z.wn,z.bn
        FROM games z JOIN owners o ON o.g=z.g WHERE z.g IN (%s) ORDER BY z.start,z.g,o.pid"""%
        ",".join("?" for _ in ids),tuple(sorted(ids))):
        opponent=bn if side==0 else wn
        targets.setdefault(opponent.lower(),[]).append((int(g),int(pid),int(start)))
    return targets

def latest_for_all(db,pid,starts):
    for t in starts:
        row=db.execute("""SELECT finish,count(*) FROM rating_history WHERE player_id=? AND finish<?
            GROUP BY finish ORDER BY finish DESC LIMIT 1""",(pid,t)).fetchone()
        if row is None or row[1]!=1: return False
    return True

def record_profile(db,pid,canonical,requested):
    now=datetime.now(UTC).isoformat()
    db.execute("""INSERT INTO players(pid,username,alias,player_uuid,original_username,canonical_username,
        source_event,cohort_batch,is_core_player,download_status,created_at,updated_at)
        VALUES (?,?,?,?,?,?,?,0,0,'targeted_validation',?,?)
        ON CONFLICT(pid) DO UPDATE SET alias=excluded.alias,
        is_core_player=max(coalesce(players.is_core_player,0),0),updated_at=excluded.updated_at""",
        (pid,canonical,requested,f"chesscom:{pid}",requested,canonical,"titled_tuesday_validation",now,now))

def supplement(db_path,events_path,raw_root,progress_path=None,max_archive_months=12,
              min_archive_month="2025-01"):
    db=sqlite3.connect(db_path)
    ensure_tables(db)
    targets=targets_for(db,events_path)
    raw_root=Path(raw_root); raw_root.mkdir(parents=True,exist_ok=True)
    progress_path=Path(progress_path or raw_root/"progress.json")
    names=list(targets)
    started=time.monotonic(); complete=skipped=failed=months_done=0
    last_write=0.0
    def progress(stage,current=None,error=None,force=False):
        nonlocal last_write
        now=time.monotonic()
        if not force and now-last_write<60: return
        elapsed=max(now-started,1)
        data={"pipeline_version":"blitz_wdl_v2","current_stage":stage,
            "total_candidate_accounts":len(names),"completed_accounts":complete+skipped+failed,
            "successful_accounts":complete,"skipped_cached_accounts":skipped,"failed_accounts":failed,
            "pending_accounts":len(names)-complete-skipped-failed,"downloaded_archive_months":months_done,
            "estimated_time_remaining_seconds":round(elapsed/max(1,complete+skipped+failed)*
                max(0,len(names)-complete-skipped-failed),1),"current_account":current,
            "last_error":error,"updated_at":datetime.now(UTC).isoformat()}
        collect.atomic(progress_path,json.dumps(data,indent=2).encode())
        print("TT_PROGRESS",json.dumps(data,separators=(",",":")),flush=True)
        last_write=now
    progress("targeted_validation_opponent_history",force=True)
    try:
        for requested,items in targets.items():
            starts=sorted({t for _,_,t in items if t>0})
            if not starts:
                failed+=1; progress("missing_target_time",requested); continue
            try:
                profile=collect.get("player/"+quote(requested,safe=""))
                pid=int(profile["player_id"]); canonical=str(profile["username"]).lower()
                record_profile(db,pid,canonical,requested)
                db.commit()
                if latest_for_all(db,pid,starts):
                    skipped+=1; progress("already_covered",requested); continue
                archive_url="player/"+quote(canonical,safe="")+"/games/archives"
                archives=collect.get(archive_url).get("archives",[])
                months={}
                for link in archives:
                    match=re.search(r"/games/(\d{4})/(\d{2})/?$",urlparse(link).path)
                    if match:
                        ym=match.group(1)+"-"+match.group(2)
                        if min_archive_month<=ym<=datetime.fromtimestamp(max(starts),UTC).strftime("%Y-%m"):
                            api_path=urlparse(link).path
                            months[ym]=api_path.removeprefix("/pub/").lstrip("/")
                manifest_path=raw_root/str(pid)/"index.json"
                manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {
                    "pid":pid,"username":canonical,"alias":requested,"player_uuid":f"chesscom:{pid}",
                    "sources":"titled_tuesday_validation","status":"downloading","months":{}}
                additions=0
                for ym,url in sorted(months.items(),reverse=True)[:max_archive_months]:
                    if latest_for_all(db,pid,starts): break
                    doc,state=read_or_download_month(raw_root,pid,ym,url,manifest)
                    if doc is None:
                        if state=="permanent_410": continue
                        continue
                    months_done+=int(state=="downloaded")
                    for game in doc["games"]:
                        if game.get("rules")!="chess" or game.get("time_class")!="blitz" or not game.get("rated"):
                            continue
                        gid=game_id(game); finish=int(game.get("end_time",0) or 0)
                        rating=own_post_rating(game,{canonical,requested})
                        if gid is None or finish<=0 or rating is None: continue
                        start=game_start(game)
                        db.execute("INSERT OR REPLACE INTO rating_history VALUES (?,?,?,?,?,?,?)",
                                   (pid,gid,start,finish,rating,1,"targeted_tt_archive"))
                        additions+=1
                    db.commit()
                if latest_for_all(db,pid,starts):
                    complete+=1
                    status="covered"
                else:
                    failed+=1
                    status="no_rating_before_all_targets"
                manifest["status"]=status; manifest["retrieved_at"]=datetime.now(UTC).isoformat()
                collect.atomic(manifest_path,json.dumps(manifest,indent=2).encode())
                db.execute("UPDATE players SET download_status=?,updated_at=? WHERE pid=?",
                           ("targeted_validation_"+status,datetime.now(UTC).isoformat(),pid))
                db.commit()
                print("TT_OPPONENT",requested,pid,status,"rating_rows",additions,flush=True)
                progress(status,requested)
            except collect.RateLimitPause:
                progress("paused_429",requested,"HTTP 429",True)
                raise
            except (collect.GoneError,ValueError,KeyError,TypeError,sqlite3.Error) as exc:
                failed+=1
                progress("account_error",requested,str(exc),True)
                print("TT_OPPONENT_ERROR",requested,str(exc),flush=True)
    except collect.RateLimitPause:
        print("TT supplement paused by HTTP 429; saved months remain resumable",flush=True)
    finally:
        progress("complete",force=True)
        db.close()
    return {"targets":len(names),"covered":complete,"already_covered":skipped,
            "uncovered_or_failed":failed,"downloaded_months":months_done}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("db",type=Path); parser.add_argument("events",type=Path)
    parser.add_argument("raw_root",type=Path)
    parser.add_argument("--max-archive-months",type=int,default=12)
    parser.add_argument("--min-archive-month",default="2025-01")
    args=parser.parse_args()
    print(json.dumps(supplement(args.db,args.events,args.raw_root,
        max_archive_months=args.max_archive_months,min_archive_month=args.min_archive_month),indent=2),flush=True)

if __name__=="__main__": main()
