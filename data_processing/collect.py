"""Serial PubAPI downloader with a separate compact-and-write worker."""
import argparse, calendar, csv, gzip, hashlib, json, os, random, re, shutil, time, threading, queue
from concurrent.futures import Future
from collections import deque
from pathlib import Path
from urllib.parse import quote, urlparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import requests

API = "https://api.chess.com/pub/"
API_REQUESTS = 0
API_SUCCESSFUL = 0
API_BYTES = 0
API_RESPONSE_BYTES = 0
API_SECONDS = 0.0
API_SUCCESS_SECONDS = 0.0
API_TTFB_SECONDS = 0.0
API_BODY_SECONDS = 0.0
JSON_PARSE_SECONDS = 0.0
COMPACT_SECONDS = 0.0
DISK_WRITE_SECONDS = 0.0
DISK_WRITE_BYTES = 0
API_TIMES = deque()
API_SUCCESS_TIMES = deque()
API_PROGRESS_CALLBACK = None
API_SESSION = requests.Session()
METRIC_LOCK = threading.Lock()

class GoneError(ValueError):
    """Permanent HTTP 410 response; this URL must not be requested again."""

class RateLimitPause(RuntimeError):
    """Persistent HTTP 429; stop cleanly and resume from saved manifests later."""

def digest(b):
    return hashlib.sha256(b).hexdigest()

def atomic(p, b):
    global DISK_WRITE_SECONDS,DISK_WRITE_BYTES
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part")
    started=time.monotonic()
    q.write_bytes(b)
    q.replace(p)
    elapsed=time.monotonic()-started
    with METRIC_LOCK:
        DISK_WRITE_SECONDS+=elapsed
        DISK_WRITE_BYTES+=len(b)

def _retry_after(value):
    try:
        return max(0.0,float(value))
    except (TypeError,ValueError):
        try: return max(0.0,parsedate_to_datetime(value).timestamp()-time.time())
        except (TypeError,ValueError,OverflowError): return 60.0

def request(path,parse_json=True):
    global API_REQUESTS,API_SUCCESSFUL,API_BYTES,API_RESPONSE_BYTES,API_SECONDS,API_SUCCESS_SECONDS
    global API_TTFB_SECONDS,API_BODY_SECONDS,JSON_PARSE_SECONDS,API_PROGRESS_CALLBACK
    contact = os.environ.get("CHESS_CONTACT", "").strip()
    agent = "BlitzWDL/1.0" + (" (" + contact + ")" if contact else "")
    headers = {"User-Agent": agent,"Accept-Encoding":"gzip"}
    for i in range(6):
        if API_PROGRESS_CALLBACK:
            API_PROGRESS_CALLBACK(path,i+1)
        req_started = time.monotonic()
        API_REQUESTS += 1
        API_TIMES.append(req_started)
        while API_TIMES and API_TIMES[0] < req_started-60:
            API_TIMES.popleft()
        try:
            r = API_SESSION.get(API + path, headers=headers, timeout=(10, 60))
        except (requests.Timeout, requests.ConnectionError):
            with METRIC_LOCK: API_SECONDS += time.monotonic()-req_started
            if i<5: time.sleep(min(60.0,2**i+random.random()))
            continue
        elapsed=time.monotonic()-req_started
        try: ttfb=max(0.0,r.elapsed.total_seconds())
        except Exception: ttfb=elapsed
        with METRIC_LOCK:
            API_SECONDS+=elapsed
            API_TTFB_SECONDS+=min(ttfb,elapsed)
            API_BODY_SECONDS+=max(0.0,elapsed-ttfb)
        try:
            wire_bytes=int(r.headers.get("Content-Length",len(r.content)))
        except (TypeError,ValueError):
            wire_bytes=len(r.content)
        API_BYTES+=wire_bytes
        API_RESPONSE_BYTES+=len(r.content)
        if r.status_code == 200:
            try:
                if parse_json:
                    parse_started=time.monotonic()
                    result=r.json()
                    with METRIC_LOCK: JSON_PARSE_SECONDS+=time.monotonic()-parse_started
                else:
                    result=r.content
                API_SUCCESSFUL+=1; API_SUCCESS_SECONDS+=elapsed
                API_SUCCESS_TIMES.append(time.monotonic())
                return result
            except requests.exceptions.JSONDecodeError:
                if i == 5:
                    raise ValueError(path+": invalid JSON")
        elif r.status_code in (401,403):
            raise SystemExit(f"HTTP {r.status_code}: stop and check access")
        elif r.status_code == 410:
            raise GoneError(f"{path} HTTP 410")
        elif r.status_code == 429:
            delay=max(60.0,_retry_after(r.headers.get("Retry-After","60")))
            if i == 5:
                raise RateLimitPause("429 persists, stop safely and resume from saved manifests")
        elif r.status_code < 500:
            raise ValueError(f"{path} HTTP {r.status_code}")
        else:
            delay=min(60.0,2**i+random.random())
        time.sleep(delay)
    raise ValueError(f"{path}: retries exhausted")

def get(path):
    return request(path,parse_json=True)

def get_bytes(path):
    return request(path,parse_json=False)

def _header_tags(pgn):
    tags={}
    for line in str(pgn or "").splitlines():
        if not line.startswith("["): break
        match=re.fullmatch(r'\[(\w+)\s+"(.*)"\]\s*',line)
        if match: tags[match[1]]=match[2]
    return tags

def _rating(value):
    try: value=int(value)
    except (TypeError,ValueError): return None
    return value if 1<=value<=9999 else None

def compact_game(game):
    tags=_header_tags(game.get("pgn"))
    start=0
    try:
        dt=datetime.strptime(tags["UTCDate"]+" "+tags["UTCTime"],"%Y.%m.%d %H:%M:%S")
        start=int(calendar.timegm(dt.timetuple()))
    except (KeyError,ValueError,OverflowError): pass
    players={}
    for side in ("white","black"):
        source=game.get(side,{}) or {}
        players[side]={"username":str(source.get("username","")).lower(),
            "rating":_rating(source.get("rating")),"result":source.get("result")}
    compact={"rules":game.get("rules"),"time_class":game.get("time_class"),
        "time_control":game.get("time_control"),"end_time":game.get("end_time"),
        "url":game.get("url"),"rated":bool(game.get("rated")),
        "tournament":game.get("tournament") or "",**players,
        "pgn_start":start,"pgn_result":tags.get("Result"),
        "pgn_white":tags.get("White"," ").strip().lower(),
        "pgn_black":tags.get("Black"," ").strip().lower(),
        "pgn_white_elo":_rating(tags.get("WhiteElo")),
        "pgn_black_elo":_rating(tags.get("BlackElo"))}
    return compact

def _compact_document(doc):
    if not isinstance(doc,dict) or not isinstance(doc.get("games"),list):
        raise ValueError("missing games array")
    raw_count=len(doc["games"])
    rows=[compact_game(g) for g in doc["games"]
          if g.get("rules")=="chess" and g.get("time_class")=="blitz"]
    return {"schema":"compact_game_v2","games":rows},raw_count

class ArchiveWriter:
    """One bounded worker overlaps month JSON parsing/compaction/writes with serial HTTP."""
    def __init__(self,max_pending=3):
        self.items=queue.Queue(maxsize=max_pending)
        self.thread=threading.Thread(target=self._worker,name="archive-compact-writer",daemon=True)
        self.thread.start()

    def submit(self,path,body,already_gzip=False):
        future=Future()
        self.items.put((Path(path),body,already_gzip,future))
        return future

    def _worker(self):
        global JSON_PARSE_SECONDS,COMPACT_SECONDS
        while True:
            item=self.items.get()
            if item is None:
                self.items.task_done(); return
            path,body,already_gzip,future=item
            try:
                if already_gzip: body=gzip.decompress(body)
                parse_started=time.monotonic()
                doc=json.loads(body)
                parsed=time.monotonic()-parse_started
                compact_started=time.monotonic()
                slim,raw_count=_compact_document(doc)
                compact_time=time.monotonic()-compact_started
                packed=gzip.compress(json.dumps(slim,separators=(",",":"),ensure_ascii=False).encode(),compresslevel=1,mtime=0)
                atomic(path,packed)
                with METRIC_LOCK:
                    JSON_PARSE_SECONDS+=parsed
                    COMPACT_SECONDS+=compact_time
                future.set_result({"sha256":digest(packed),"games":len(slim["games"]),
                    "api_games":raw_count,"schema":"compact_game_v2","bytes":len(packed)})
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                self.items.task_done()

    def close(self):
        self.items.put(None)
        self.items.join()
        self.thread.join()

    def __enter__(self): return self
    def __exit__(self,typ,value,tb): self.close()

def _doc_from_compact(path):
    global JSON_PARSE_SECONDS
    started=time.monotonic()
    doc=json.loads(gzip.decompress(Path(path).read_bytes()))
    with METRIC_LOCK: JSON_PARSE_SECONDS+=time.monotonic()-started
    if not isinstance(doc.get("games"),list): raise ValueError("bad compact cache")
    return doc

def _available_months(canonical,old,lo,hi):
    saved=old.get("available_months")
    if isinstance(saved,list): return sorted({m for m in saved if lo<=m<hi})
    if old.get("status") in ("complete","complete_with_410") and old.get("months"):
        return sorted({m for m in old["months"] if lo<=m<hi})
    if old.get("status") in ("complete","complete_with_410") and old.get("months"):
        return sorted({m for m in old["months"] if lo<=m<hi})
    prefix="player/"+quote(canonical,safe="")+"/games/"
    links=get(prefix+"archives").get("archives")
    if not isinstance(links,list): raise ValueError("bad archive index")
    found_months=set()
    for link in links:
        match=re.search(r"/games/(\d{4})/(\d{2})/?$",urlparse(link).path)
        if not match: raise ValueError("unexpected archive URL")
        ym="-".join(match.groups())
        if lo<=ym<hi: found_months.add(ym)
    return sorted(found_months)

def _valid_history_game(game):
    try:
        start=int(game.get("pgn_start",0)); finish=int(game["end_time"])
        white=game["white"]; black=game["black"]
        base=re.fullmatch(r"(\d+)(?:\+(\d+))?",str(game.get("time_control","")))
        expected={"1-0":0,"1/2-1/2":1,"0-1":2}.get(game.get("pgn_result"))
        wr,br=white.get("result"),black.get("result")
        wloss={"checkmated","timeout","resigned","lose","abandoned"}
        draw={"agreed","stalemate","repetition","insufficient","50move","timevsinsufficient"}
        actual=0 if wr=="win" and br in wloss else 1 if wr in draw and br in draw else 2 if br=="win" and wr in wloss else -1
        valid_names=(game.get("pgn_white")==white.get("username") and game.get("pgn_black")==black.get("username"))
        rated=bool(game.get("rated"))
        return (start>0 and start<finish and expected in (0,1,2) and actual==expected and valid_names
            and base is not None and int(base[1])>0
            and _rating(white.get("rating")) is not None and _rating(black.get("rating")) is not None,
            rated)
    except (KeyError,TypeError,ValueError): return False,False

def _warmup_satisfied(games,earliest):
    histories={}
    rated=False
    for game in games:
        valid,is_rated=_valid_history_game(game)
        try: finish=int(game.get("end_time",0))
        except (TypeError,ValueError): continue
        if not valid or finish>=earliest: continue
        gid=game.get("url")
        histories[gid]=game
        if is_rated: rated=True
    return len(histories)>=15 and rated

def _load_cached_month(path):
    return _doc_from_compact(path)["games"]

def fetch_months(row,root,lo,hi,on_month=None,known_player_ids=None,writer=None,
                 years=("2025",),warmup_needed=False,cached_info=None):
    name=row["username"].strip().lower()
    old=dict(cached_info or {})
    if old:
        pid=int(old["pid"])
        canonical=str(old.get("canonical_username",old.get("username",name))).lower()
    else:
        profile=get("player/"+quote(name,safe=""))
        pid=int(profile["player_id"]); canonical=str(profile["username"]).lower()
    if row.get("player_id") and int(row["player_id"])!=pid:
        raise ValueError("identity mismatch "+name)
    if known_player_ids and pid in known_player_ids:
        return pid,0,0,0,0,0,0,True
    home=Path(root)/str(pid); marker=home/"index.json"
    if marker.exists(): old=json.loads(marker.read_text())
    avail=_available_months(canonical,old,lo,hi)
    if old and (old.get("lo"),old.get("hi"),int(old.get("pid",pid)))!=(lo,hi,pid):
        raise ValueError("new date range needs a new snapshot directory")
    months=dict(old.get("months",{})); now=datetime.now(timezone.utc).isoformat()
    record=dict(pid=pid,player_uuid=f"chesscom:{pid}",username=canonical,alias=name,
        original_username=old.get("original_username",name),canonical_username=canonical,
        sources=row.get("sources",old.get("sources","")),
        cohort_batch=row.get("cohort_batch",old.get("cohort_batch","seed42")),
        lo=lo,hi=hi,available_months=avail,months=months,created_at=old.get("created_at",now),
        status="downloading",expected_months=0,download_stage=",".join(years),retrieved=now)
    if writer is None: writer=ArchiveWriter(max_pending=3)

    # Convert any old full-response cache to the compact schema exactly once.
    migrations=[]
    for ym,meta in list(months.items()):
        path=home/(ym+".json.gz")
        if not path.exists() or meta.get("permanent") or meta.get("terminal"): continue
        blob=path.read_bytes(); actual=digest(blob)
        cached_doc=None
        try: cached_doc=json.loads(gzip.decompress(blob))
        except (ValueError,KeyError,TypeError,EOFError): pass
        if meta.get("sha256") and actual!=meta["sha256"]:
            compacted=(isinstance(cached_doc,dict) and cached_doc.get("schema")=="compact_game_v2"
                       and isinstance(cached_doc.get("games"),list))
            if not compacted:
                months[ym]={"error":"hash mismatch or invalid cache","terminal":True,
                            "expected":meta.get("sha256"),"actual":actual}
                continue
        else:
            compacted=(isinstance(cached_doc,dict) and cached_doc.get("schema")=="compact_game_v2"
                       and isinstance(cached_doc.get("games"),list))
        if compacted:
            meta.setdefault("api_games",int(meta.get("games",len(cached_doc["games"]))))
            meta["sha256"]=actual; meta["schema"]="compact_game_v2"
            meta["games"]=len(cached_doc["games"])
        else:
            migrations.append((ym,writer.submit(path,blob,already_gzip=True)))
    for ym,future in migrations:
        try: months[ym]=future.result()
        except (ValueError,KeyError,TypeError,EOFError,OSError) as exc:
            months[ym]={"error":"legacy cache conversion failed: "+str(exc)}
    record["months"]=months

    selected=[]
    if warmup_needed:
        target_games=[]
        for ym in avail:
            if not ym.startswith("2025-"): continue
            p=home/(ym+".json.gz")
            if p.exists():
                try: target_games.extend(_load_cached_month(p))
                except (ValueError,KeyError,TypeError,EOFError): pass
        valid_targets=[g for g in target_games if _valid_history_game(g)[0]]
        if valid_targets:
            earliest=min(int(g["pgn_start"]) for g in valid_targets)
            history=[]
            for ym in sorted((m for m in avail if m.startswith("2024-")),reverse=True):
                if _warmup_satisfied(history,earliest): break
                path=home/(ym+".json.gz"); meta=months.get(ym,{})
                if meta.get("permanent") or meta.get("terminal"): continue
                if path.exists() and meta.get("sha256") and digest(path.read_bytes())==meta["sha256"]:
                    games=_load_cached_month(path); history.extend(games); selected.append(ym); continue
                if path.exists() and meta.get("error") and meta.get("terminal"): continue
                try:
                    if path.exists() and not meta.get("sha256"):
                        result=writer.submit(path,path.read_bytes(),already_gzip=True).result()
                    else:
                        body=get_bytes("player/"+quote(canonical,safe="")+"/games/"+ym.replace("-","/"))
                        result=writer.submit(path,body).result()
                    months[ym]=result
                    history.extend(_load_cached_month(path)); selected.append(ym)
                except GoneError as exc:
                    months[ym]={"error":str(exc),"permanent":True}
                    selected.append(ym)
                except (ValueError,KeyError,TypeError,EOFError,OSError) as exc:
                    months[ym]={"error":str(exc)}
                    selected.append(ym)
                record["months"]=months; record["retrieved"]=datetime.now(timezone.utc).isoformat()
                atomic(marker,json.dumps(record,indent=2).encode())
            record["warmup_months_needed"]=selected
    else:
        year_set=set(map(str,years))
        selected=sorted(ym for ym in avail if ym[:4] in year_set)
        if "2025" in year_set:
            selected.sort(key=lambda ym:(0 if ym.startswith("2025-") else 1,ym))
        elif "2024" in year_set:
            selected.sort(reverse=True)

    record["expected_months"]=len(selected)
    record["retrieved"]=datetime.now(timezone.utc).isoformat()
    record["months"]=months
    atomic(marker,json.dumps(record,indent=2).encode())
    reused=downloaded=failed=0; api_rows=0; pending=[]
    def flush_pending():
        nonlocal downloaded,reused,failed
        while pending:
            ym,future,state=pending.pop(0)
            try:
                meta=future.result(); months[ym]=meta
                if state=="downloaded": downloaded+=1
                else: reused+=1
                if on_month: on_month(pid,ym,state,int(meta.get("games",0)))
            except (ValueError,KeyError,TypeError,EOFError,OSError) as exc:
                months[ym]={"error":str(exc)}; failed+=1
                if on_month: on_month(pid,ym,"failed",0)
            record["months"]=months; record["retrieved"]=datetime.now(timezone.utc).isoformat()
            atomic(marker,json.dumps(record,indent=2).encode())

    for ym in selected:
        path=home/(ym+".json.gz"); prior=months.get(ym,{})
        if prior.get("permanent") or prior.get("terminal"): continue
        if path.exists() and prior.get("schema")=="compact_game_v2" and prior.get("sha256"):
            blob=path.read_bytes()
            if digest(blob)==prior["sha256"]:
                reused+=1
                if on_month: on_month(pid,ym,"reused",int(prior.get("games",0)))
                continue
        if path.exists() and prior.get("sha256") and digest(path.read_bytes())!=prior["sha256"]:
            try:
                cached=json.loads(gzip.decompress(path.read_bytes()))
                if cached.get("schema")=="compact_game_v2":
                    months[ym]={"sha256":digest(path.read_bytes()),"games":len(cached.get("games",[])),
                                "schema":"compact_game_v2","recovered":True}
                    reused+=1; continue
                raise ValueError("cached hash mismatch")
            except (ValueError,KeyError,TypeError,EOFError):
                months[ym]={"error":"hash mismatch","terminal":True}
                failed+=1
                if on_month: on_month(pid,ym,"hash_mismatch",0)
                continue
        if path.exists() and not prior.get("sha256"):
            try:
                body=path.read_bytes()
                future=writer.submit(path,body,already_gzip=True)
                pending.append((ym,future,"recovered")); continue
            except OSError as exc:
                months[ym]={"error":str(exc)}; failed+=1; continue
        try:
            body=get_bytes("player/"+quote(canonical,safe="")+"/games/"+ym.replace("-","/"))
            pending.append((ym,writer.submit(path,body),"downloaded"))
        except RateLimitPause:
            flush_pending()
            raise
        except GoneError as exc:
            months[ym]={"error":str(exc),"permanent":True}
            if on_month: on_month(pid,ym,"permanent_410",0)
        except (ValueError,KeyError) as exc:
            months[ym]={"error":str(exc)}; failed+=1
            if on_month: on_month(pid,ym,"failed",0)

    flush_pending()
    selected_failed=sum(1 for ym in selected if "error" in months.get(ym,{}))
    selected_retryable=sum(1 for ym in selected if "error" in months.get(ym,{}) and not months[ym].get("permanent"))
    permanent=sum(bool(m.get("permanent")) for m in months.values())
    record["status"]="partial" if selected_retryable>0 else ("complete_with_410" if permanent else "complete")
    record["failed_months"]=sum("error" in m and not m.get("permanent") for m in months.values())
    record["permanent_410_months"]=permanent
    record["completed_months"]=sum("sha256" in m or bool(m.get("permanent")) for m in months.values())
    record["retrieved"]=datetime.now(timezone.utc).isoformat(); record["months"]=months
    atomic(marker,json.dumps(record,indent=2).encode())
    rows=sum(int(m.get("api_games",m.get("games",0))) for ym,m in months.items() if ym in selected)
    bytes_written=sum((home/(ym+".json.gz")).stat().st_size for ym in selected if (home/(ym+".json.gz")).exists())
    return pid,selected_failed,rows,len(selected),reused,int(downloaded),bytes_written,False

def _known_players(path):
    ids=set(); names={}
    if not path or not Path(path).exists(): return ids,names
    with Path(path).open(encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row: continue
            if len(row)>=2:
                if row[0].strip().lower() in ("username","name"): continue
                try: pid=int(row[1])
                except ValueError: continue
                ids.add(pid); names[row[0].strip().lower()]=pid
            else:
                try: ids.add(int(row[0]))
                except ValueError: continue
    return ids,names

def _cached_name_map(root):
    mapped={}
    for marker in Path(root).glob("*/index.json"):
        try: info=json.loads(marker.read_text())
        except (OSError,ValueError): continue
        for key in ("username","alias","original_username","canonical_username"):
            name=str(info.get(key) or "").strip().lower()
            if name: mapped[name]=info
    return mapped

def main():
    p=argparse.ArgumentParser()
    p.add_argument("roster"); p.add_argument("root",type=Path)
    p.add_argument("--lo",default="2024-01"); p.add_argument("--hi",default="2026-01")
    p.add_argument("--limit",type=int,default=500); p.add_argument("--offset",type=int,default=0)
    p.add_argument("--known-player-ids",type=Path)
    p.add_argument("--years",default="2025",help="comma-separated archive years to fetch")
    p.add_argument("--warmup-needed",action="store_true",
                   help="fetch only as many recent 2024 months as early 2025 windows need")
    a=p.parse_args()
    if a.lo>=a.hi or a.limit<1 or a.offset<0: p.error("check dates or limit")
    a.root.mkdir(parents=True,exist_ok=True)
    rows={}
    with open(a.roster,encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            username=row["username"].strip().lower()
            if not username or any(c.isspace() for c in username): raise ValueError("bad username")
            if username in rows and rows[username].get("player_id")!=row.get("player_id"):
                raise ValueError("conflicting ids")
            rows[username]=row
    full_order=sorted(rows,key=lambda username:digest(("42|"+username).encode()))
    ordered=full_order[a.offset:a.offset+a.limit]
    if not ordered: p.error("empty cohort shard")
    years=tuple(y.strip() for y in a.years.split(",") if y.strip())
    known_ids,known_names=_known_players(a.known_player_ids)
    cached_names=_cached_name_map(a.root)
    initial_network_accounts=sum(1 for u in ordered if u not in known_names and u not in cached_names)
    permanent_path=a.root/"permanent_410.json"; unresolved_path=a.root/"unresolved.json"
    known_path=a.root/"already_in_pilot.json"
    permanent=json.loads(permanent_path.read_text()) if permanent_path.exists() else {}
    unresolved=json.loads(unresolved_path.read_text()) if unresolved_path.exists() else {}
    known_aliases=json.loads(known_path.read_text()) if known_path.exists() else {}
    stage="2024_history_warmup" if a.warmup_needed else "download_"+"_".join(years)
    global API_PROGRESS_CALLBACK
    ids=set(); started=time.monotonic(); start_iso=datetime.now(timezone.utc).isoformat()
    processed=failed_accounts=skipped_cached=network_accounts=0
    network_elapsed=0.0
    last_success=last_error=None; current_account=current_pid=current_month=current_month_state=None
    current_month_rows=0; current_request=current_attempt=None; last_progress=0.0
    totals={"raw_games":0,"months":0,"downloaded_months":0,"reused_months":0,"failed_months":0}

    def progress(force=False):
        nonlocal last_progress
        now=time.monotonic()
        if not force and now-last_progress<60: return
        elapsed=max(now-started,1e-6); pending=max(0,len(ordered)-processed)
        network_share=network_accounts/max(1,processed)
        network_pending=(max(0,initial_network_accounts-network_accounts) if not a.warmup_needed
                         else round(pending*network_share))
        network_account_seconds=network_elapsed/max(1,network_accounts)
        eta=network_account_seconds*network_pending if network_accounts>=10 else None
        span=min(60.0,elapsed)
        while API_SUCCESS_TIMES and API_SUCCESS_TIMES[0]<now-60: API_SUCCESS_TIMES.popleft()
        recent=sum(1 for t in API_SUCCESS_TIMES if t>=now-60)
        estimated_per_account=API_SUCCESSFUL/max(1,network_accounts)
        remaining_requests=round(estimated_per_account*network_pending) if network_accounts>=5 else None
        try: disk=shutil.disk_usage(a.root); used,free,total=disk.used,disk.free,disk.total
        except OSError: used=free=total=None
        state={"pipeline_version":"blitz_wdl_v2","current_stage":stage,"start_time":start_iso,
            "updated_at":datetime.now(timezone.utc).isoformat(),"elapsed_time_seconds":round(elapsed,1),
            "total_candidate_accounts":len(full_order),"selected_shard_accounts":len(ordered),
            "shard_offset":a.offset,"completed_accounts":a.offset+processed,"pending_accounts":pending,
            "skipped_cached_accounts":skipped_cached,"failed_accounts":failed_accounts,
            "accounts_with_network_work":network_accounts,"estimated_network_accounts_remaining":network_pending,
            "current_account":current_account,"current_player_id":current_pid,"current_month":current_month,
            "current_month_state":current_month_state,"current_month_rows":current_month_rows,
            "current_request":current_request,"current_request_attempt":current_attempt,
            "expected_archive_months":totals["months"],"downloaded_archive_months":totals["downloaded_months"],
            "failed_archive_months":totals["failed_months"],"raw_games":totals["raw_games"],
            "requests_attempted":API_REQUESTS,"successful_requests":API_SUCCESSFUL,
            "http_average_success_seconds":round(API_SUCCESS_SECONDS/max(1,API_SUCCESSFUL),4) if API_SUCCESSFUL else None,
            "http_average_ttfb_seconds":round(API_TTFB_SECONDS/max(1,API_REQUESTS),4) if API_REQUESTS else None,
            "http_average_body_transfer_seconds":round(API_BODY_SECONDS/max(1,API_REQUESTS),4) if API_REQUESTS else None,
            "success_requests_per_second":round(API_SUCCESSFUL/elapsed,4),
            "rolling_success_requests_per_second":round(recent/span,4) if span else 0,
            "remaining_requests_estimate":remaining_requests,
            "estimated_time_remaining_seconds":round(eta,1) if eta is not None else None,
            "network_bytes":API_BYTES,"response_bytes_decoded":API_RESPONSE_BYTES,
            "network_download_mib_per_second":round(API_BYTES/elapsed/1024/1024,4),
            "json_parse_seconds_total":round(JSON_PARSE_SECONDS,3),
            "metadata_compaction_seconds_total":round(COMPACT_SECONDS,3),
            "disk_write_seconds_total":round(DISK_WRITE_SECONDS,3),"disk_write_bytes":DISK_WRITE_BYTES,
            "current_disk_usage_bytes":used,"free_disk_space_bytes":free,"filesystem_total_bytes":total,
            "last_success_timestamp":last_success,"last_error":last_error}
        atomic(a.root/"progress.json",json.dumps(state,indent=2).encode())
        print("PROGRESS",json.dumps(state,separators=(",",":")),flush=True)
        last_progress=now

    def on_request(path,attempt):
        nonlocal current_request,current_attempt
        current_request,current_attempt=path,attempt; progress()

    def on_month(pid,ym,state,rows_count):
        nonlocal current_pid,current_month,current_month_state,current_month_rows,last_success,last_error
        current_pid,current_month,current_month_state,current_month_rows=pid,ym,state,rows_count
        if state in ("downloaded","reused","recovered"): last_success=datetime.now(timezone.utc).isoformat()
        elif state in ("failed","hash_mismatch","invalid_cache"): last_error=f"{pid}/{ym}: {state}"
        progress()

    def save_ledgers():
        atomic(permanent_path,json.dumps(permanent,indent=2).encode())
        atomic(unresolved_path,json.dumps(unresolved,indent=2).encode())
        atomic(known_path,json.dumps(known_aliases,indent=2).encode())

    API_PROGRESS_CALLBACK=on_request
    progress(force=True)
    try:
        with ArchiveWriter(max_pending=3) as writer:
            for position,username in enumerate(ordered,1):
                account_started=time.monotonic(); requests_before=API_SUCCESSFUL
                current_account=username; current_pid=current_month=current_month_state=None; current_month_rows=0
                player_id=None; state="cached"; account_rows=account_months=reused=downloaded=failed=raw_size=0
                if username in known_names:
                    player_id=known_names[username]; ids.add(player_id); state="ALREADY_IN_PILOT"
                    known_aliases[username]=player_id; skipped_cached+=1
                elif username in permanent:
                    state="PERMANENT_410"; failed=1; failed_accounts+=1
                else:
                    try:
                        (player_id,failed,account_rows,account_months,reused,downloaded,raw_size,known_pilot)=fetch_months(
                            rows[username],a.root,a.lo,a.hi,on_month,known_ids,writer,years,
                            a.warmup_needed,cached_names.get(username))
                        ids.add(player_id)
                        if known_pilot:
                            state="ALREADY_IN_PILOT"; known_aliases[username]=player_id; skipped_cached+=1
                        else:
                            state="partial" if failed else ("reused" if downloaded==0 and reused else "downloaded")
                        unresolved.pop(username,None); last_success=datetime.now(timezone.utc).isoformat()
                        marker=a.root/str(player_id)/"index.json"
                        if marker.exists():
                            info=json.loads(marker.read_text())
                            for name in (info.get("username"),info.get("alias"),info.get("original_username"),info.get("canonical_username")):
                                if name: cached_names[str(name).lower()]=info
                    except GoneError as exc:
                        state="PERMANENT_410"; permanent[username]={"reason":str(exc),"recorded":datetime.now(timezone.utc).isoformat()}
                        failed=1; failed_accounts+=1; last_error=f"{username}: {exc}"
                    except RateLimitPause:
                        processed=position-1; progress(force=True); raise
                    except (ValueError,KeyError,TypeError,OSError) as exc:
                        state="UNRESOLVED"; unresolved[username]={"reason":str(exc),"last_attempt":datetime.now(timezone.utc).isoformat()}
                        failed_accounts+=1; failed=1; last_error=f"{username}: {exc}"
                totals["raw_games"]+=account_rows; totals["months"]+=account_months
                totals["downloaded_months"]+=downloaded; totals["reused_months"]+=reused
                totals["failed_months"]+=failed; processed=position; save_ledgers()
                if API_SUCCESSFUL>requests_before:
                    network_accounts+=1; network_elapsed+=max(0.0,time.monotonic()-account_started)
                print(username,player_id or "-",state,f"accounts={position}/{len(ordered)}",
                    f"unique_players={len(ids)}",f"months={account_months}",f"downloaded_months={downloaded}",
                    f"reused_months={reused}",f"failed_months={failed}",
                    f"success_rps={API_SUCCESSFUL/max(time.monotonic()-started,1e-6):.3f}",flush=True)
                progress(force=True)
    finally:
        API_PROGRESS_CALLBACK=None
    progress(force=True)
    print("collection_stage_complete",stage,"accounts",len(ordered),"unique_players",len(ids),
        "metrics",json.dumps({"successful_requests":API_SUCCESSFUL,"attempts":API_REQUESTS,
        "http_seconds":round(API_SECONDS,2),"http_success_seconds":round(API_SUCCESS_SECONDS,2),
        "json_parse_seconds":round(JSON_PARSE_SECONDS,2),
        "compact_seconds":round(COMPACT_SECONDS,2),"disk_write_seconds":round(DISK_WRITE_SECONDS,2),
        "network_bytes":API_BYTES,"disk_write_bytes":DISK_WRITE_BYTES},separators=(",",":")),flush=True)

if __name__ == "__main__":
    try:
        main()
    except RateLimitPause as e:
        print("PAUSED_429",str(e),"Resume with the same command; successful months are cached.",flush=True)
        raise SystemExit(75)
