"""Deduplicate TT history needs by player-month and collect exact month sets."""
import csv
import hashlib
import json
import sqlite3
import subprocess
import sys
import re
import time
from collections import defaultdict
from datetime import datetime,timezone
from pathlib import Path
from collections import Counter,deque
from urllib.parse import quote

from data_processing import collect
from data_processing.collect import digest
from data_processing.index_games import stamp

UTC=timezone.utc

def _stamp_month(month):
    year,mon=map(int,month.split("-"))
    return year*12+mon-1

def _month_from_stamp(value):
    year=value//12; mon=value%12+1
    return f"{year:04d}-{mon:02d}"

def month_range(start,end):
    a,b=_stamp_month(start),_stamp_month(end)
    return [_month_from_stamp(value) for value in range(a,b+1)]

def ensure_queue(db):
    db.execute("""CREATE TABLE IF NOT EXISTS tt_archive_queue(
      player_key TEXT,username TEXT,player_id INTEGER,canonical_username TEXT,scope TEXT,
      year INTEGER,month INTEGER,event_ids TEXT,target_count INTEGER,status TEXT,
      error TEXT,updated_at TEXT,PRIMARY KEY(player_key,year,month)) WITHOUT ROWID""")
    db.commit()

def _core_name_map(main_db):
    db=sqlite3.connect(main_db)
    mapping={}
    for pid,username,alias,original,canonical,is_core in db.execute("""SELECT pid,username,alias,
       original_username,canonical_username,coalesce(is_core_player,1) FROM players"""):
        canonical=(canonical or username or "").strip().lower()
        scope="core" if is_core else "external"
        for name in (username,alias,original,canonical):
            key=str(name or "").strip().lower()
            if not key: continue
            value=(int(pid),canonical,scope)
            if key not in mapping: mapping[key]=value
            elif mapping[key]!=value: mapping[key]=None
    db.close()
    return mapping

def resolve_player_identities(events_db,main_db,raw_root,progress_callback=None):
    """Resolve unique TT target participants once to stable player IDs."""
    events_db=Path(events_db); raw_root=Path(raw_root)
    profile_root=raw_root/"profiles"; profile_root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(events_db)
    db.execute("""CREATE TABLE IF NOT EXISTS tt_player_identities(
      username TEXT PRIMARY KEY,player_id INTEGER,canonical_username TEXT,scope TEXT,
      status TEXT,error TEXT,source TEXT,updated_at TEXT)""")
    main_names=_core_name_map(main_db)
    names=set()
    for white,black in db.execute("""SELECT t.white_username,t.black_username FROM tt_games t
      JOIN tt_events e ON e.event_id=t.event_id WHERE e.split!='excluded'"""):
        names.update(str(x).strip().lower() for x in (white,black) if x)
    resolved=failed=cached=0
    for position,username in enumerate(sorted(names),1):
        existing=db.execute("SELECT status FROM tt_player_identities WHERE username=?",(username,)).fetchone()
        if existing and existing[0] in ("resolved","permanent"):
            cached+=1; continue
        known=main_names.get(username)
        if known is not None:
            pid,canonical,scope=known
            db.execute("INSERT OR REPLACE INTO tt_player_identities VALUES (?,?,?,?,?,?,?,?)",
                (username,pid,canonical,scope,"resolved",None,"main_index",datetime.now(UTC).isoformat()))
            resolved+=1
        else:
            cache=profile_root/(hashlib.sha256(username.encode()).hexdigest()[:20]+".json")
            try:
                if cache.exists(): profile=json.loads(cache.read_text()); cached+=1
                else:
                    response=collect.get("player/"+quote(username,safe=""))
                    profile={"player_id":int(response["player_id"]),
                        "username":str(response["username"]).strip().lower()}
                    collect.atomic(cache,json.dumps(profile,separators=(",",":")).encode())
                pid=int(profile["player_id"]); canonical=str(profile["username"]).strip().lower()
                if not canonical: raise ValueError("empty canonical username")
                db.execute("INSERT OR REPLACE INTO tt_player_identities VALUES (?,?,?,?,?,?,?,?)",
                    (username,pid,canonical,"external","resolved",None,"profile",datetime.now(UTC).isoformat()))
                resolved+=1
            except collect.GoneError as exc:
                db.execute("INSERT OR REPLACE INTO tt_player_identities VALUES (?,?,?,?,?,?,?,?)",
                    (username,None,username,"external","permanent",str(exc),"profile",datetime.now(UTC).isoformat()))
                failed+=1
            except (ValueError,KeyError,TypeError,OSError) as exc:
                db.execute("INSERT OR REPLACE INTO tt_player_identities VALUES (?,?,?,?,?,?,?,?)",
                    (username,None,username,"external","unresolved",str(exc),"profile",datetime.now(UTC).isoformat()))
                failed+=1
        if position%100==0 or position==len(names):
            db.commit()
            progress={"stage":"resolve_identities",
                "participants":len(names),"processed":position,"resolved":resolved,
                "failed":failed,"cached":cached,"updated_at":datetime.now(UTC).isoformat()}
            (raw_root/"identity_progress.json").write_text(json.dumps(progress,indent=2)+"\n")
            if progress_callback: progress_callback(progress)
    db.commit(); db.close()
    return {"participants":len(names),"resolved":resolved,"failed":failed,"cached":cached}

def plan_initial_queue(events_db,main_db,queue_db,history_floor="2025-01"):
    """Plan target/intervening months; request older months only after checking history."""
    db=sqlite3.connect(events_db); ensure_queue(db)
    identities={str(name).lower():(pid,canonical,scope,status) for name,pid,canonical,scope,status in
        db.execute("SELECT username,player_id,canonical_username,scope,status FROM tt_player_identities")}
    targets=defaultdict(lambda:{"events":set(),"months":set(),"counts":Counter(),"identity":None})
    unresolved=set()
    rows=db.execute("""SELECT t.white_username,t.black_username,e.event_id,e.event_date,e.split
       FROM tt_games t JOIN tt_events e ON e.event_id=t.event_id
       WHERE e.split IN ('test','seen','review')""").fetchall()
    for white,black,eid,event_date,split in rows:
        target_month=str(event_date)[:7]
        for username in (white,black):
            name=str(username or "").strip().lower()
            if not name: continue
            identity=identities.get(name)
            if not identity or identity[3]!="resolved": unresolved.add(name); continue
            pid,canonical,scope,_=identity; key=f"pid:{int(pid)}"
            item=targets[key]; item["events"].add(int(eid)); item["months"].add(target_month)
            item["counts"][target_month]+=1; item["identity"]=(int(pid),canonical,scope)
    planned=0
    now=datetime.now().astimezone().isoformat()
    for player_key,item in targets.items():
        event_months=sorted(item["months"])
        if not event_months: continue
        player_id,canonical,scope=item["identity"]
        first,last=event_months[0],event_months[-1]
        months=set(month_range(first,last))
        # Archives are keyed by game-end month. Add a following month for an
        # event on the final three UTC dates so a cross-month finish is found.
        for event_id in item["events"]:
            event_date=db.execute("SELECT event_date FROM tt_events WHERE event_id=?",(event_id,)).fetchone()[0]
            date=datetime.fromisoformat(event_date).date()
            next_month=_month_from_stamp(_stamp_month(event_date[:7])+1)
            if date.day>=28 and next_month>last: months.add(next_month)
        for ym in sorted(months):
            if ym.startswith("2024-"): raise ValueError("TT new-history queue must not request 2024")
            year,mon=map(int,ym.split("-"))
            existing=db.execute("SELECT status FROM tt_archive_queue WHERE player_key=? AND year=? AND month=?",
                (player_key,year,mon)).fetchone()
            if existing:
                status=existing[0]
            else:
                status="planned"
            db.execute("INSERT OR REPLACE INTO tt_archive_queue VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                (player_key,canonical,player_id,canonical,scope,year,mon,
                 json.dumps(sorted(item["events"])),int(item["counts"].get(ym,0)),status,None,now))
            planned+=1
    db.commit(); db.close()
    return {"players":len(targets),"unresolved_players":len(unresolved),
        "player_month_tasks":planned}

def _queue_rosters(queue_db,raw_root):
    raw_root=Path(raw_root); raw_root.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(queue_db)
    rows=db.execute("""SELECT player_key,username,player_id,canonical_username,scope,
       year,month,event_ids,target_count FROM tt_archive_queue WHERE status IN ('planned','retry')
       ORDER BY scope,username,year,month""").fetchall()
    grouped=defaultdict(lambda:{"months":set(),"events":set(),"target_count":0,"player_id":None,"canonical":None,"scope":None})
    for key,username,pid,canonical,scope,year,month,event_ids,count in rows:
        item=grouped[(scope,username)]; item["months"].add(f"{year:04d}-{month:02d}")
        item["events"].update(json.loads(event_ids)); item["target_count"]=max(item["target_count"],int(count))
        item["player_id"]=pid; item["canonical"]=canonical; item["scope"]=scope
    db.close()
    outputs={}
    for scope in ("core","external"):
        roster=raw_root/f"queue_{scope}.csv"
        entries=[(username,item) for (entry_scope,username),item in grouped.items() if entry_scope==scope]
        with roster.open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f); writer.writerow(("username","player_id","canonical_username","sources","cohort_batch","requested_months"))
            for username,item in sorted(entries):
                writer.writerow((username,item["player_id"] or "",item["canonical"] or username,
                    "+".join(map(str,sorted(item["events"]))),"tt2026_"+scope,
                    json.dumps(sorted(item["months"]))))
        outputs[scope]={"roster":roster,"players":len(entries),
            "months":sum(len(item["months"]) for _,item in entries)}
    return outputs

def collect_planned_months(queue_db,raw_root,python=sys.executable,progress_callback=None,
                           progress_interval_seconds=60,processing_workers=4,
                           max_pending_compactions=8):
    """Run serial collector passes over only planned player-months."""
    raw_root=Path(raw_root); raw_root.mkdir(parents=True,exist_ok=True)
    outputs=_queue_rosters(queue_db,raw_root); results={}
    for scope,lo,hi in (("core","2025-01","2027-01"),("external","2025-01","2027-01")):
        item=outputs[scope]
        if not item["players"]: results[scope]={"status":"empty",**item}; continue
        root=raw_root/scope
        cmd=[str(python),"-u","-m","data_processing.collect",str(item["roster"]),str(root),
             "--lo",lo,"--hi",hi,"--years","2025","--limit",str(item["players"]),
             "--processing-workers",str(processing_workers),
             "--max-pending-compactions",str(max_pending_compactions)]
        process=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[2])
        last_emit=0.0
        while process.poll() is None:
            child_progress=root/"progress.json"
            if progress_callback and child_progress.exists() and time.monotonic()-last_emit>=progress_interval_seconds:
                try: progress_callback(scope,json.loads(child_progress.read_text()))
                except (OSError,ValueError): pass
                last_emit=time.monotonic()
            time.sleep(1)
        rc=process.wait()
        if progress_callback:
            child_progress=root/"progress.json"
            if child_progress.exists():
                try: progress_callback(scope,json.loads(child_progress.read_text()))
                except (OSError,ValueError): pass
        results[scope]={"status":"complete" if rc==0 else "paused","return_code":rc,**item}
        if rc: break
    return results

def reconcile_queue(queue_db,raw_root):
    """Mark exact requested months by manifest hash/error status and record stable IDs."""
    root=Path(raw_root); manifests={}
    unresolved_by_name={}; permanent_by_name={}
    for scope in ("core","external"):
        unresolved_path=root/scope/"unresolved.json"
        permanent_path=root/scope/"permanent_410.json"
        if unresolved_path.exists():
            try: unresolved_by_name.update({str(k).lower():v for k,v in json.loads(unresolved_path.read_text()).items()})
            except (OSError,ValueError,TypeError): pass
        if permanent_path.exists():
            try: permanent_by_name.update({str(k).lower():v for k,v in json.loads(permanent_path.read_text()).items()})
            except (OSError,ValueError,TypeError): pass
        for marker in (root/scope).glob("*/index.json"):
            try: info=json.loads(marker.read_text())
            except (OSError,ValueError): continue
            for name in (info.get("username"),info.get("alias"),info.get("original_username"),info.get("canonical_username")):
                key=str(name or "").strip().lower()
                if key: manifests[(scope,key)]=info
    db=sqlite3.connect(queue_db); ensure_queue(db)
    for key,username,pid,canonical,scope,year,month in db.execute(
        "SELECT player_key,username,player_id,canonical_username,scope,year,month FROM tt_archive_queue").fetchall():
        info=manifests.get((scope,str(username).lower()))
        if info is None:
            name=str(username).lower()
            if name in permanent_by_name:
                status="permanent"; error=permanent_by_name[name].get("reason") if isinstance(permanent_by_name[name],dict) else str(permanent_by_name[name])
            elif name in unresolved_by_name:
                error=unresolved_by_name[name].get("reason") if isinstance(unresolved_by_name[name],dict) else str(unresolved_by_name[name])
                status="failed_terminal" if "HTTP 404" in str(error) else "retry"
            else: continue
            db.execute("UPDATE tt_archive_queue SET status=?,error=?,updated_at=? WHERE player_key=? AND year=? AND month=?",
                (status,error,datetime.now().astimezone().isoformat(),key,year,month))
            continue
        ym=f"{year:04d}-{month:02d}"; meta=info.get("months",{}).get(ym)
        if meta and meta.get("sha256"):
            status="cached" if meta.get("recovered") or meta.get("schema")=="compact_game_v2" else "downloaded"
            error=None
        elif meta and meta.get("error"):
            error=meta.get("error")
            status="permanent" if meta.get("permanent") else (
                "failed_terminal" if meta.get("terminal") or "HTTP 404" in str(error) else "retry")
        elif ym not in set(info.get("available_months",[])):
            status="confirmed_empty"; error=None
        else:
            status="planned"; error=None
        stable_key=f"pid:{int(info['pid'])}"
        db.execute("UPDATE tt_archive_queue SET player_key=?,player_id=?,canonical_username=?,status=?,error=?,updated_at=? WHERE player_key=? AND year=? AND month=?",
            (stable_key,int(info["pid"]),info.get("canonical_username",info.get("username")),status,error,
             datetime.now().astimezone().isoformat(),key,year,month))
    db.commit(); db.close()
    return sqlite3.connect(queue_db).execute("SELECT status,count(*) FROM tt_archive_queue GROUP BY status").fetchall()

def _continuous_history_and_rating(db,pid,target_start):
    rows=db.execute("""SELECT z.g,z.start,z.finish,z.yw,z.jw,z.jb,z.bad,z.conflict
      FROM owners o JOIN games z ON z.g=o.g
      WHERE o.pid=? AND z.finish<? ORDER BY z.finish,z.g""",(pid,target_start)).fetchall()
    ties=Counter(row[2] for row in rows)
    gaps=[]
    for ym, in db.execute("SELECT ym FROM gaps WHERE pid=?",(pid,)):
        try:
            year,month=map(int,ym.split("-"))
            start=stamp(ym)
            next_ym=f"{year+int(month==12):04d}-{month%12+1:02d}"
            gaps.append((max(0,start-86400),stamp(next_ym)+86400))
        except (ValueError,TypeError):
            continue
    history=deque(maxlen=15); previous=0
    for gid,start,finish,yw,jw,jb,bad,conflict in rows:
        if any(previous<end and finish>=gap_start for gap_start,end in gaps): history.clear()
        invalid_month=any(gap_start<=finish<end for gap_start,end in gaps)
        overlap=start<=previous
        previous=finish
        if invalid_month or bad or conflict or yw not in (0,1,2) or not (jw and jb) or ties[finish]>1:
            history.clear(); continue
        if overlap: history.clear()
        history.append((gid,finish))
    rated=db.execute("""SELECT game_id,finish FROM rating_history
      WHERE player_id=? AND finish<? ORDER BY finish DESC,game_id DESC LIMIT 2""",
      (pid,target_start)).fetchall()
    rating_ready=bool(rated) and not (len(rated)>1 and rated[0][1]==rated[1][1])
    trailing_gap=bool(history) and any(start<target_start and end>history[0][1] for start,end in gaps)
    return len(history)==15 and rating_ready and not trailing_gap

def plan_backfill_queue(test_db,queue_db,raw_root,history_floor="2025-01"):
    """Add one earlier available archive month for each player still lacking a full view."""
    test_db=Path(test_db); queue_db=Path(queue_db); raw_root=Path(raw_root)
    db=sqlite3.connect(test_db); ensure_queue(db)
    name_map={}
    for pid,username,alias,canonical in db.execute("""SELECT pid,username,alias,canonical_username
      FROM players"""):
        for name in (username,alias,canonical):
            key=str(name or "").strip().lower()
            if key:
                if key not in name_map: name_map[key]=int(pid)
                elif name_map[key]!=int(pid): name_map[key]=None
    targets=[]
    for gid,eid,white,black,event_date,start in db.execute("""SELECT t.game_id,t.event_id,
      t.white_username,t.black_username,e.event_date,g.start
      FROM tt_games t JOIN tt_events e ON e.event_id=t.event_id
      LEFT JOIN games g ON g.g=t.game_id WHERE e.split IN ('test','seen','review')"""):
        targets.append((int(gid),int(eid),str(white).lower(),str(black).lower(),event_date,start))
    requests={}
    unresolved_targets=0
    for gid,eid,white,black,event_date,start in targets:
        if start is None:
            unresolved_targets+=1
            continue
        target_start=int(start)
        pids=[name_map.get(white),name_map.get(black)]
        for username,pid in zip((white,black),pids):
            if pid is None or not _continuous_history_and_rating(db,pid,target_start):
                key=(username,pid)
                entry=requests.setdefault(key,{"events":set(),"target_month":event_date[:7]})
                entry["events"].add(eid)
                entry["target_month"]=min(entry["target_month"],event_date[:7])
    added=0; now=datetime.now().astimezone().isoformat()
    for (username,pid),info in requests.items():
        queue_scope=db.execute("SELECT scope FROM tt_archive_queue WHERE player_id=? OR username=? LIMIT 1",
            (pid,username)).fetchone()
        scope=queue_scope[0] if queue_scope else "external"
        root=raw_root/scope
        marker=None
        if pid is not None and (root/str(pid)/"index.json").exists(): marker=root/str(pid)/"index.json"
        elif root.exists():
            for candidate in root.glob("*/index.json"):
                try: item=json.loads(candidate.read_text())
                except (OSError,ValueError): continue
                if username in {str(item.get(k) or "").lower() for k in ("username","alias","original_username","canonical_username")}:
                    marker=candidate; pid=int(item["pid"]); break
        if marker is None:
            continue
        info_doc=json.loads(marker.read_text()); available=sorted(m for m in info_doc.get("available_months",[])
            if history_floor<=m<info["target_month"])
        loaded_min=min((f"{year:04d}-{month:02d}" for year,month in db.execute(
            "SELECT year,month FROM tt_archive_queue WHERE player_id=? OR username=?",(pid,username))),default=info["target_month"])
        completed={ym for ym,meta in info_doc.get("months",{}).items()
            if meta.get("sha256") or meta.get("permanent")}
        has_archive_manifest=db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archive_manifest'").fetchone()
        if has_archive_manifest:
            completed.update(str(ym) for (ym,) in db.execute(
                "SELECT ym FROM archive_manifest WHERE pid=? AND status='downloaded'",(pid,)))
        choices=[m for m in available if m<loaded_min and m not in completed]
        if not choices:
            continue
        ym=choices[-1]
        player_key=f"pid:{pid}"
        year,month=map(int,ym.split("-"))
        exists=db.execute("SELECT 1 FROM tt_archive_queue WHERE player_key=? AND year=? AND month=?",
            (player_key,year,month)).fetchone()
        if exists: continue
        db.execute("INSERT INTO tt_archive_queue VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (player_key,username,pid,info_doc.get("canonical_username",username),scope,year,month,
             json.dumps(sorted(info["events"])),1,"planned","backfill_history",now))
        added+=1
    db.commit(); db.close()
    return {"candidate_target_games":len(targets),"players_needing_history":len(requests),
        "unmatched_target_games":unresolved_targets,"backfill_months_added":added}
