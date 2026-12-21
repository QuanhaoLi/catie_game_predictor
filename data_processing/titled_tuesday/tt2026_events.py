"""Fetch and freeze 2026 Titled Tuesday event, round, group, and game metadata."""
import csv
import ast
import json
import re
import sqlite3
import time
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlsplit

from data_processing import collect

UTC=timezone.utc
STATUSES={"test","seen","review","excluded"}

def load_catalog(path,seen_event_ids=(),review_event_ids=(),excluded_event_ids=()):
    events={}
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            eid=int(row["event_id"])
            slug=urlsplit(row["source_url"]).path.rstrip("/").split("/")[-1]
            if not slug or eid in events: raise ValueError("duplicate or empty TT event id")
            match=re.search(r"-(\d+)$",slug)
            if match and int(match.group(1))!=eid: raise ValueError(("slug/event id mismatch",eid,slug))
            status=str(row.get("split",row.get("status","review"))).strip().lower()
            if status not in STATUSES: raise ValueError(("unknown event status",eid,status))
            if eid in set(map(int,excluded_event_ids)): status="excluded"
            elif eid in set(map(int,seen_event_ids)): status="seen"
            elif eid in set(map(int,review_event_ids)): status="review"
            events[eid]={"event_id":eid,"event_date":row["event_date"],"slug":slug,
                         "source_url":row["source_url"],"split":status}
    if not events: raise ValueError("empty 2026 TT catalog")
    return events

def _username(url_or_name):
    if isinstance(url_or_name,dict):
        url_or_name=url_or_name.get("username") or url_or_name.get("@id") or url_or_name.get("url") or ""
    text=str(url_or_name or "").strip()
    if not text: return ""
    if text.startswith("{") and text.endswith("}"):
        try:
            value=ast.literal_eval(text)
            if isinstance(value,dict): return _username(value)
        except (ValueError,SyntaxError):
            pass
    parsed=urlsplit(text)
    if parsed.scheme or parsed.netloc:
        parts=[x for x in parsed.path.split("/") if x]
        if parts and parts[0]=="pub": parts=parts[1:]
        if len(parts)>=2 and parts[0]=="player": return parts[1].lower()
        return ""
    return text.lower()

def _endpoint_ref(value,slug,round_no=None):
    if isinstance(value,int):
        if round_no is None: return f"tournament/{slug}/{value}"
        return f"tournament/{slug}/{round_no}/{value}"
    text=str(value or "").strip()
    if not text: raise ValueError("empty tournament endpoint URL")
    parsed=urlsplit(text)
    if parsed.scheme:
        if parsed.hostname!="api.chess.com" or not parsed.path.startswith("/pub/tournament/"+slug+"/"):
            raise ValueError("unexpected tournament endpoint URL "+text)
        return parsed.path.removeprefix("/pub/").lstrip("/")
    suffix=text.strip("/")
    if suffix.startswith("tournament/"): return suffix
    if round_no is None: return f"tournament/{slug}/{suffix}"
    return f"tournament/{slug}/{round_no}/{suffix}"

def _cache_json(path,fetch,progress,sanitize):
    path=Path(path)
    if path.exists():
        progress["cached_responses"]+=1
        value=sanitize(json.loads(path.read_text()))
        collect.atomic(path,json.dumps(value,ensure_ascii=False,separators=(",",":")).encode())
        return value
    before_requests=collect.API_REQUESTS; before_successful=collect.API_SUCCESSFUL
    try:
        value=sanitize(fetch())
    except Exception:
        attempts=max(1,collect.API_REQUESTS-before_requests)
        successes=max(0,collect.API_SUCCESSFUL-before_successful)
        progress["total_requests"]+=attempts
        progress["successful_requests"]+=successes
        progress["failed_requests"]+=max(0,attempts-successes)
        raise
    attempts=max(1,collect.API_REQUESTS-before_requests)
    successes=max(1,collect.API_SUCCESSFUL-before_successful)
    progress["total_requests"]+=attempts
    progress["successful_requests"]+=successes
    progress["failed_requests"]+=max(0,attempts-successes)
    collect.atomic(path,json.dumps(value,ensure_ascii=False,separators=(",",":")).encode())
    return value

def _sanitize_game(game):
    if game.get("game_id"):
        game_id=int(game["game_id"]); game_url=game.get("game_url") or game.get("url")
    else:
        game_url=game.get("url")
        gid_match=re.search(r"/(?:game/live|live/game)/(\d+)/?$",urlsplit(str(game_url or "")).path)
        if not gid_match: return None
        game_id=int(gid_match.group(1))
    white=_username(game.get("white") or game.get("white_username"))
    black=_username(game.get("black") or game.get("black_username"))
    if not white or not black: return None
    return {"game_id":game_id,"game_url":game_url,
        "white_username":white,"black_username":black,
        "time_control":game.get("time_control"),"time_class":game.get("time_class"),
        "rules":game.get("rules"),"tournament_url":game.get("tournament"),
        "start_time":game.get("start_time"),"end_time":game.get("end_time")}

def _sanitize_profile(data):
    settings=data.get("settings") or {}
    return {"name":data.get("name"),"url":data.get("url"),
        "status":data.get("status"),"finish_time":data.get("finish_time"),
        "settings":{k:settings.get(k) for k in (
            "rules","time_class","time_control","is_rated","is_official",
            "time_increment","registered_user_count","total_rounds")},
        "rounds":data.get("rounds",[]),
        "players":[{"username":x.get("username"),"status":x.get("status")}
            for x in data.get("players",[]) if isinstance(x,dict) and x.get("username")]}

def _sanitize_round(data):
    return {"groups":data.get("groups",[]),
        "players":[{"username":x.get("username"),"is_advancing":x.get("is_advancing")}
            for x in data.get("players",[]) if isinstance(x,dict) and x.get("username")],
        "games":[x for x in (_sanitize_game(g) for g in data.get("games",[]) or []) if x]}

def _sanitize_group(data):
    return {"fair_play_removals":data.get("fair_play_removals",[]),
        "players":[{"username":x.get("username"),"points":x.get("points"),
                     "is_advancing":x.get("is_advancing")}
            for x in data.get("players",[]) if isinstance(x,dict) and x.get("username")],
        "games":[x for x in (_sanitize_game(g) for g in data.get("games",[]) or []) if x]}

def _normalized_control(value,increment=None):
    text=str(value or "").strip()
    match=re.fullmatch(r"(\d+)(?:\+(\d+))?",text)
    if not match: return text
    base=int(match.group(1)); inc=int(match.group(2) or (increment or 0))
    return f"{base}+{inc}"

def _group_ref(link,slug,round_no,number):
    if isinstance(link,str) and (link.startswith("http://") or link.startswith("https://")):
        return _endpoint_ref(link,slug,round_no)
    value=link.get("url") if isinstance(link,dict) else link
    if value is None: value=number
    text=str(value).strip("/")
    if text.startswith("tournament/"):
        return text
    if text.isdigit(): return f"tournament/{slug}/{round_no}/{text}"
    return _endpoint_ref(value,slug,round_no)

def ensure_tables(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS tt_events(
      event_id INTEGER PRIMARY KEY,event_date TEXT,slug TEXT,source_url TEXT,split TEXT,
      api_status TEXT,finish_time INTEGER,rules TEXT,time_class TEXT,time_control TEXT,
      registered_players INTEGER,total_rounds INTEGER,rounds_seen INTEGER,groups_seen INTEGER,
      raw_game_count INTEGER,unique_game_count INTEGER,duplicate_game_count INTEGER,
      validation_status TEXT,error TEXT,fetched_at TEXT);
    CREATE TABLE IF NOT EXISTS tt_rounds(
      event_id INTEGER,round_number INTEGER,url TEXT,status TEXT,players_count INTEGER,
      groups_count INTEGER,raw_game_count INTEGER,unique_game_count INTEGER,error TEXT,
      PRIMARY KEY(event_id,round_number));
    CREATE TABLE IF NOT EXISTS tt_groups(
      event_id INTEGER,round_number INTEGER,group_number INTEGER,url TEXT,status TEXT,
      players_count INTEGER,raw_game_count INTEGER,unique_game_count INTEGER,error TEXT,
      PRIMARY KEY(event_id,round_number,group_number));
    CREATE TABLE IF NOT EXISTS tt_players(
      event_id INTEGER,username TEXT,source TEXT,PRIMARY KEY(event_id,username,source));
    CREATE TABLE IF NOT EXISTS tt_player_identities(
      username TEXT PRIMARY KEY,player_id INTEGER,canonical_username TEXT,scope TEXT,
      status TEXT,error TEXT,source TEXT,updated_at TEXT);
    CREATE TABLE IF NOT EXISTS tt_games(
      game_id INTEGER PRIMARY KEY,event_id INTEGER,round_number INTEGER,group_number INTEGER,
      game_url TEXT,white_username TEXT,black_username TEXT,time_control TEXT,
      time_class TEXT,rules TEXT,tournament_url TEXT,start_time INTEGER,end_time INTEGER,
      source_status TEXT);
    """)
    db.commit()

def collect_catalog(catalog_path,raw_root,db_path,cutoff_date="2026-12-20",expected_rounds=11,
                   progress_callback=None,seen_event_ids=(),review_event_ids=(),excluded_event_ids=()):
    events=load_catalog(catalog_path,seen_event_ids,review_event_ids,excluded_event_ids)
    raw_root=Path(raw_root); db_path=Path(db_path)
    raw_root.mkdir(parents=True,exist_ok=True); db_path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(db_path); ensure_tables(db)
    started=time.monotonic()
    progress={"pipeline_version":"tt2026_v1","current_stage":"collect_events",
        "started_at":datetime.now(UTC).isoformat(),"elapsed_seconds":0.0,
        "total_events":len(events),"completed_events":0,
        "total_rounds":0,"completed_rounds":0,"total_groups":0,"completed_groups":0,
        "total_requests":0,"successful_requests":0,"failed_requests":0,
        "cached_responses":0,"last_success_time":None,"last_error":None}
    def emit():
        elapsed=max(time.monotonic()-started,1e-6)
        progress["elapsed_seconds"]=round(elapsed,1)
        progress["updated_at"]=datetime.now(UTC).isoformat()
        progress["successful_requests_per_second"]=round(progress["successful_requests"]/elapsed,4)
        done=max(progress["completed_events"],1)
        avg_requests=progress["total_requests"]/done
        remaining_events=max(0,progress["total_events"]-progress["completed_events"])
        remaining_rounds=max(0,progress["total_rounds"]-progress["completed_rounds"])
        remaining_groups=max(0,progress["total_groups"]-progress["completed_groups"])
        remaining=int(round(remaining_events*avg_requests+remaining_rounds+remaining_groups))
        progress["remaining_requests_estimate"]=remaining
        rate=progress["successful_requests_per_second"]
        progress["estimated_time_remaining_seconds"]=round(remaining/rate,1) if rate>0 else None
        (raw_root/"progress.json").write_text(json.dumps(progress,indent=2)+"\n")
        if progress_callback: progress_callback(dict(progress))
    emit()
    for eid,event in events.items():
        event_dir=raw_root/"events"/str(eid); event_dir.mkdir(parents=True,exist_ok=True)
        try:
            profile=_cache_json(event_dir/"profile.json",
                lambda:collect.get("tournament/"+event["slug"]),progress,_sanitize_profile)
            settings=profile.get("settings") or {}
            api_status=str(profile.get("status","")).lower()
            finish=profile.get("finish_time")
            rules=str(settings.get("rules","")).lower()
            time_class=str(settings.get("time_class","")).lower()
            time_control=str(settings.get("time_control","")).strip()
            normalized_control=_normalized_control(time_control,settings.get("time_increment"))
            status=event["split"]
            flags=[]
            if api_status!="finished": flags.append("event_not_finished")
            if not finish: flags.append("missing_finish_time")
            elif datetime.fromtimestamp(int(finish),UTC).date().isoformat()>cutoff_date:
                flags.append("event_after_cutoff")
            if finish and datetime.fromtimestamp(int(finish),UTC).date().isoformat()!=event["event_date"]:
                flags.append("event_finish_date_mismatch")
            if rules!="chess": flags.append("rules_not_chess")
            if time_class!="blitz": flags.append("time_class_not_blitz")
            if normalized_control!="300+0": flags.append("time_control_not_5_plus_0")
            if settings.get("is_official") is False: flags.append("not_official")
            if settings.get("is_rated") is False: flags.append("event_unrated")
            if expected_rounds and len(profile.get("rounds") or [])!=int(expected_rounds):
                flags.append("round_count_mismatch")
            if not flags and status in ("test","seen"): validation_status="verified"
            else:
                validation_status="review"
                if status in ("test","seen"): status="review"
            rounds=profile.get("rounds") or []
            if not isinstance(rounds,list): raise ValueError("tournament rounds must be a list")
            # Rebuild game-derived names on resume; older cache versions may
            # have stringified player objects instead of extracting username.
            with db: db.execute("DELETE FROM tt_players WHERE event_id=? AND source='game'",(eid,))
            progress["total_rounds"]+=len(rounds)
            event_players=set()
            for row in profile.get("players",[]) or []:
                name=_username(row.get("username")) if isinstance(row,dict) else _username(row)
                if name: event_players.add((name,"profile"))
            event_game_ids=set(); event_game_rows={}; duplicate_count=0; round_errors=[]; groups_seen=0
            event_raw_game_count=0
            for r_index,round_link in enumerate(rounds,1):
                round_endpoint=_endpoint_ref(round_link,event["slug"])
                round_cache=event_dir/f"round-{r_index:02d}.json"
                try:
                    round_data=_cache_json(round_cache,
                        lambda ep=round_endpoint:collect.get(ep),progress,_sanitize_round)
                    round_players=set()
                    for item in round_data.get("players",[]) or []:
                        name=_username(item.get("username")) if isinstance(item,dict) else _username(item)
                        if name: round_players.add(name); event_players.add((name,"round"))
                    direct_games=round_data.get("games",[]) or []
                    round_game_ids=set()
                    round_raw_game_count=len(direct_games)
                    for game in direct_games:
                        if not isinstance(game,dict) or not game.get("game_id"):
                            continue
                        gid=game["game_id"]; round_game_ids.add(gid)
                        if gid in event_game_ids: duplicate_count+=1
                        else: event_game_ids.add(gid); event_game_rows[gid]=(r_index,0,game)
                        event_players.add((game["white_username"],"game")); event_players.add((game["black_username"],"game"))
                    groups=round_data.get("groups",[]) or []
                    if not isinstance(groups,list): raise ValueError("round groups must be a list")
                    round_error=None
                    if not groups and not direct_games:
                        round_error="round has neither group URLs nor direct games"
                        round_errors.append(f"round {r_index}: {round_error}")
                        progress["last_error"]=f"{eid} round {r_index}: {round_error}"
                    progress["total_groups"]+=len(groups)
                    for group_index,group_link in enumerate(groups,1):
                        group_endpoint=_group_ref(group_link,event["slug"],r_index,group_index)
                        group_cache=event_dir/f"round-{r_index:02d}-group-{group_index:03d}.json"
                        try:
                            group_data=_cache_json(group_cache,
                                lambda ep=group_endpoint:collect.get(ep),progress,_sanitize_group)
                            group_players=set()
                            for item in group_data.get("players",[]) or []:
                                name=_username(item.get("username")) if isinstance(item,dict) else _username(item)
                                if name: group_players.add(name); event_players.add((name,"group"))
                            group_game_ids=set()
                            group_raw_game_count=len(group_data.get("games",[]) or [])
                            round_raw_game_count+=group_raw_game_count
                            event_raw_game_count+=group_raw_game_count
                            sanitized=[]
                            for game in group_data.get("games",[]) or []:
                                if not isinstance(game,dict) or not game.get("game_id"):
                                    continue
                                gid=game["game_id"]; group_game_ids.add(gid); sanitized.append(game)
                                event_players.add((game["white_username"],"game")); event_players.add((game["black_username"],"game"))
                                if gid in event_game_ids: duplicate_count+=1
                                else: event_game_ids.add(gid); event_game_rows[gid]=(r_index,group_index,game)
                            round_game_ids.update(group_game_ids)
                            with db:
                                db.execute("INSERT OR REPLACE INTO tt_groups VALUES (?,?,?,?,?,?,?,?,?)",
                                    (eid,r_index,group_index,group_endpoint,"complete",len(group_players),group_raw_game_count,len(group_game_ids),None))
                            groups_seen+=1; progress["completed_groups"]+=1
                        except (ValueError,KeyError,TypeError,OSError) as exc:
                            round_error=str(exc); round_errors.append(f"round {r_index} group {group_index}: {exc}")
                            progress["last_error"]=f"{eid} round {r_index} group {group_index}: {exc}"
                            with db:
                                db.execute("INSERT OR REPLACE INTO tt_groups VALUES (?,?,?,?,?,?,?,?,?)",
                                    (eid,r_index,group_index,group_endpoint,"error",0,0,0,str(exc)))
                    event_raw_game_count+=len(direct_games)
                    with db:
                        db.execute("INSERT OR REPLACE INTO tt_rounds VALUES (?,?,?,?,?,?,?,?,?)",
                            (eid,r_index,round_endpoint,"complete" if not round_error else "partial",len(round_players),len(groups),round_raw_game_count,len(round_game_ids),round_error))
                    progress["completed_rounds"]+=1
                except (ValueError,KeyError,TypeError,OSError) as exc:
                    round_errors.append(f"round {r_index}: {exc}")
                    progress["last_error"]=f"{eid} round {r_index}: {exc}"
                    with db:
                        db.execute("INSERT OR REPLACE INTO tt_rounds VALUES (?,?,?,?,?,?,?,?,?)",
                            (eid,r_index,round_endpoint,"error",0,0,0,0,str(exc)))
                progress["last_success_time"]=datetime.now(UTC).isoformat()
                emit()
            for name,source in sorted(event_players):
                db.execute("INSERT OR IGNORE INTO tt_players VALUES (?,?,?)",(eid,name,source))
            for gid,(round_no,group_no,game) in event_game_rows.items():
                db.execute("INSERT OR REPLACE INTO tt_games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (gid,eid,round_no,group_no,game["game_url"],game["white_username"],game["black_username"],
                     game["time_control"],game["time_class"],game["rules"],game["tournament_url"],
                     game.get("start_time"),game.get("end_time"),"group_api"))
            if round_errors and status in ("test","seen"):
                status="review"
                validation_status="review"
                flags.append("incomplete_round_or_group_data")
            with db:
                db.execute("INSERT OR REPLACE INTO tt_events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (eid,event["event_date"],event["slug"],event["source_url"],status,api_status,
                     int(finish) if finish else None,rules,time_class,time_control,
                     int(settings.get("registered_user_count") or 0),int(settings.get("total_rounds") or len(rounds)),
                     len(rounds),groups_seen,event_raw_game_count,
                     len(event_game_ids),duplicate_count,validation_status,"; ".join(flags+round_errors) or None,
                     datetime.now(UTC).isoformat()))
            db.commit()
        except (ValueError,KeyError,TypeError,OSError) as exc:
            progress["last_error"]=f"{eid}: {exc}"
            with db:
                db.execute("INSERT OR REPLACE INTO tt_events(event_id,event_date,slug,source_url,split,validation_status,error,fetched_at) VALUES (?,?,?,?,?,?,?,?)",
                    (eid,event["event_date"],event["slug"],event["source_url"],"review","error",str(exc),datetime.now(UTC).isoformat()))
        else:
            progress["completed_events"]+=1
            progress["last_success_time"]=datetime.now(UTC).isoformat()
        emit()
    db.close()
    return progress
