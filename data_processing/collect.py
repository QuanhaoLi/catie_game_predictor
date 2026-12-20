"""Serial PubAPI reader. Inputs are public event identifiers or verified usernames."""
import argparse, csv, gzip, hashlib, json, os, random, re, shutil, time
from collections import deque
from pathlib import Path
from urllib.parse import quote, urlparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import requests

API = "https://api.chess.com/pub/"
API_REQUESTS = 0
API_BYTES = 0
API_SECONDS = 0.0
API_TIMES = deque()
API_PROGRESS_CALLBACK = None
API_SESSION = requests.Session()

class GoneError(ValueError):
    """Permanent HTTP 410 response; this URL must not be requested again."""

class RateLimitPause(RuntimeError):
    """Persistent HTTP 429; stop cleanly and resume from saved manifests later."""

def digest(b):
    return hashlib.sha256(b).hexdigest()

def atomic(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part")
    q.write_bytes(b)
    q.replace(p)

def get(path):
    global API_REQUESTS, API_BYTES, API_SECONDS, API_PROGRESS_CALLBACK
    contact = os.environ.get("CHESS_CONTACT", "").strip()
    agent = "BlitzWDL/1.0" + (" (" + contact + ")" if contact else "")
    headers = {"User-Agent": agent}
    for i in range(6):
        if API_PROGRESS_CALLBACK:
            API_PROGRESS_CALLBACK(path,i+1)
        time.sleep(0.4)
        delay = 2**i + random.random()
        req_started = time.monotonic()
        API_REQUESTS += 1
        API_TIMES.append(req_started)
        while API_TIMES and API_TIMES[0] < req_started-60:
            API_TIMES.popleft()
        try:
            r = API_SESSION.get(API + path, headers=headers, timeout=(10, 60))
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.JSONDecodeError):
            API_SECONDS += time.monotonic()-req_started
            time.sleep(delay)
            continue
        API_SECONDS += time.monotonic()-req_started
        try:
            API_BYTES += int(r.headers.get("Content-Length", len(r.content)))
        except (TypeError,ValueError):
            API_BYTES += len(r.content)
        if r.status_code == 200:
            try:
                return r.json()
            except requests.exceptions.JSONDecodeError:
                if i == 5:
                    raise ValueError(path+": invalid JSON")
        elif r.status_code in (401,403):
            raise SystemExit(f"HTTP {r.status_code}: stop and check access")
        elif r.status_code == 410:
            raise GoneError(f"{path} HTTP 410")
        elif r.status_code == 429:
            retry = r.headers.get("Retry-After", "60")
            try:
                wait = int(retry)
            except ValueError:
                wait = parsedate_to_datetime(retry).timestamp() - time.time()
            delay = max(60,delay,wait)
            if i == 5:
                raise RateLimitPause("429 persists, stop safely and resume from saved manifests")
        elif r.status_code < 500:
            raise ValueError(f"{path} HTTP {r.status_code}")
        time.sleep(delay)
    raise ValueError(f"{path}: retries exhausted")

def fetch_months(row, root, lo, hi, on_month=None,known_player_ids=None):
    name = row["username"].strip().lower()
    info = get("player/" + quote(name, safe=""))
    pid = int(info["player_id"])
    if row.get("player_id") and int(row["player_id"]) != pid:
        raise ValueError("identity mismatch " + name)
    if known_player_ids and pid in known_player_ids:
        return pid,0,0,0,0,0,0,True
    canonical = info["username"].lower()
    prefix = "player/" + quote(canonical, safe="") + "/games/"
    links = get(prefix + "archives")["archives"]
    if not isinstance(links, list):
        raise ValueError("bad archive index")
    avail = set()
    for link in links:
        found = re.search(r"/games/(\d{4})/(\d{2})/?$", urlparse(link).path)
        if not found:
            raise ValueError("unexpected archive URL")
        ym = "-".join(found.groups())
        if lo <= ym < hi:
            avail.add(ym)
    home = root / str(pid)
    marker = home / "index.json"
    old = json.loads(marker.read_text()) if marker.exists() else {}
    if old and (old["lo"],old["hi"],old["pid"]) != (lo,hi,pid):
        raise ValueError("new date range needs a new snapshot directory")
    months = dict(old.get("months",{}))
    now=datetime.now(timezone.utc).isoformat()
    record = dict(pid=pid,player_uuid=f"chesscom:{pid}",username=canonical,alias=name,
                  original_username=name,canonical_username=canonical,
                  sources=row.get("sources",old.get("sources","")),
                  cohort_batch=row.get("cohort_batch",old.get("cohort_batch","seed42")),
                  lo=lo,hi=hi,months=months,created_at=old.get("created_at",now),
                  status="downloading",expected_months=len(avail),
                  retrieved=now)
    atomic(marker,json.dumps(record,indent=2).encode())
    reused = downloaded = 0
    for ym in sorted(avail):
        p = home / (ym + ".json.gz")
        prior = months.get(ym,{})
        if prior.get("permanent") or prior.get("terminal"):
            if on_month: on_month(pid,ym,"permanent",int(prior.get("games",0)))
            continue
        if p.exists():
            b = p.read_bytes()
            actual = digest(b)
            if prior.get("sha256"):
                if actual == prior["sha256"]:
                    reused += 1
                    if on_month: on_month(pid,ym,"reused",int(prior.get("games",0)))
                    continue
                months[ym] = {"error":"hash mismatch", "terminal":True,
                              "expected":prior["sha256"],"actual":actual}
                record["retrieved"] = datetime.now(timezone.utc).isoformat()
                atomic(marker,json.dumps(record,indent=2).encode())
                if on_month: on_month(pid,ym,"hash_mismatch",0)
                continue
            try:
                local_doc = json.loads(gzip.decompress(b))
                if not isinstance(local_doc.get("games"),list):
                    raise ValueError("missing games array in unmanifested cache")
                months[ym] = {"sha256":actual,"games":len(local_doc["games"]),"recovered":True}
                reused += 1
                record["retrieved"] = datetime.now(timezone.utc).isoformat()
                atomic(marker,json.dumps(record,indent=2).encode())
                if on_month: on_month(pid,ym,"recovered",len(local_doc["games"]))
                continue
            except (ValueError,KeyError,TypeError,EOFError) as e:
                months[ym] = {"error":"invalid unmanifested cache: "+str(e)}
                record["retrieved"] = datetime.now(timezone.utc).isoformat()
                atomic(marker,json.dumps(record,indent=2).encode())
                if on_month: on_month(pid,ym,"invalid_cache",0)
                continue
        try:
            doc = get(prefix + ym.replace("-", "/"))
            if not isinstance(doc.get("games"), list):
                raise ValueError("missing games array")
            b = gzip.compress(json.dumps(doc, separators=(",",":")).encode(), mtime=0)
            atomic(p, b)
            months[ym] = {"sha256": digest(b), "games": len(doc["games"])}
            downloaded += 1
            month_state = "downloaded"
            month_rows = len(doc["games"])
        except GoneError as e:
            months[ym] = {"error":str(e),"permanent":True}
            month_state,month_rows = "permanent_410",0
        except (ValueError, KeyError) as e:
            months[ym] = {"error": str(e)}
            month_state,month_rows = "failed",0
        record["retrieved"] = datetime.now(timezone.utc).isoformat()
        atomic(marker,json.dumps(record,indent=2).encode())
        if on_month: on_month(pid,ym,month_state,month_rows)
    failed = sum("error" in x for x in months.values())
    rows = sum(int(x.get("games",0)) for x in months.values())
    raw_bytes = sum((home/(ym+".json.gz")).stat().st_size for ym,x in months.items()
                    if "sha256" in x and (home/(ym+".json.gz")).exists())
    permanent = sum(bool(x.get("permanent")) for x in months.values())
    record["status"] = "partial" if failed>permanent else ("complete_with_410" if permanent else "complete")
    record["failed_months"] = failed
    record["permanent_410_months"] = permanent
    record["completed_months"] = sum("sha256" in x or bool(x.get("permanent")) for x in months.values())
    record["retrieved"] = datetime.now(timezone.utc).isoformat()
    atomic(marker,json.dumps(record,indent=2).encode())
    return pid,failed,rows,len(avail),reused,downloaded,raw_bytes,False

def main():
    p = argparse.ArgumentParser()
    p.add_argument("roster")
    p.add_argument("root", type=Path)
    p.add_argument("--lo", default="2024-01")
    p.add_argument("--hi", default="2026-01")
    p.add_argument("--limit", type=int, default=500)
    p.add_argument("--offset",type=int,default=0,
                   help="skip this many names in the fixed SHA-256 seed order for disjoint shards")
    p.add_argument("--known-player-ids",type=Path,
                   help="one stable player_id per line; skip accounts already present in the pilot")
    a = p.parse_args()
    if a.lo >= a.hi or a.limit < 1 or a.offset<0:
        p.error("check dates or limit")
    a.root.mkdir(parents=True,exist_ok=True)
    rows = {}
    with open(a.roster, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            u = r["username"].strip().lower()
            if not u or any(c.isspace() for c in u):
                raise ValueError("bad username")
            if u in rows and rows[u].get("player_id") != r.get("player_id"):
                raise ValueError("conflicting ids")
            rows[u] = r
    full_order = sorted(rows,key=lambda x:digest(("42|"+x).encode()))
    ordered = full_order[a.offset:a.offset+a.limit]
    if not ordered:
        p.error("empty cohort shard")
    permanent_path = a.root/"permanent_410.json"
    unresolved_path = a.root/"unresolved.json"
    known_path=a.root/"already_in_pilot.json"
    permanent = json.loads(permanent_path.read_text()) if permanent_path.exists() else {}
    unresolved = json.loads(unresolved_path.read_text()) if unresolved_path.exists() else {}
    known_aliases=json.loads(known_path.read_text()) if known_path.exists() else {}
    known_player_ids=set()
    if a.known_player_ids and a.known_player_ids.exists():
        known_player_ids={int(v) for v in a.known_player_ids.read_text().split() if v.strip()}
    global API_PROGRESS_CALLBACK
    ids = set()
    totals = dict(archive_rows=0,archive_months=0,reused_months=0,downloaded_months=0,
                  raw_bytes=0,failed_months=0)
    started = time.monotonic()
    start_iso = datetime.now(timezone.utc).isoformat()
    processed = failed_accounts = skipped_cached = 0
    last_success = last_error = None
    current_account = current_pid = current_month = current_month_state = None
    current_month_rows = 0
    last_progress = 0.0

    def progress(force=False,request=None,attempt=None):
        nonlocal last_progress
        now = time.monotonic()
        if not force and now-last_progress < 60:
            return
        elapsed = max(now-started,1e-6)
        pending = max(0,len(ordered)-processed)
        global_pending = max(0,len(full_order)-a.offset-processed)
        eta = elapsed/processed*pending if processed else None
        window_span = min(60.0,elapsed)
        requests_60s = sum(t >= now-60 for t in API_TIMES)
        current_raw = totals["raw_bytes"]
        if current_pid is not None:
            d = a.root/str(current_pid)
            if d.exists():
                current_raw += sum(f.stat().st_size for f in d.glob("*.json.gz"))
        try:
            disk = shutil.disk_usage(a.root)
            used_bytes,free_bytes,total_bytes = disk.used,disk.free,disk.total
        except OSError:
            used_bytes=free_bytes=total_bytes=None
        state = {
            "pipeline_version":"blitz_wdl_v2",
            "start_time":start_iso,
            "updated_at":datetime.now(timezone.utc).isoformat(),
            "elapsed_time_seconds":round(elapsed,1),
            "current_stage":"collect",
            "current_account":current_account,
            "current_player_id":current_pid,
            "current_month":current_month,
            "current_month_state":current_month_state,
            "current_month_rows":current_month_rows,
            "current_request":request,
            "current_request_attempt":attempt,
            "total_candidate_accounts":len(full_order),
            "selected_shard_accounts":len(ordered),
            "shard_offset":a.offset,
            "completed_accounts":a.offset+processed,
            "skipped_cached_accounts":skipped_cached,
            "failed_accounts":failed_accounts,
            "pending_accounts":global_pending,
            "expected_archive_months":totals["archive_months"],
            "downloaded_archive_months":totals["downloaded_months"],
            "failed_archive_months":totals["failed_months"],
            "raw_games":totals["archive_rows"],
            "standard_blitz_games":None,
            "unique_games":None,
            "player_views":None,
            "usable_target_games":None,
            "usable_samples":None,
            "high_elo_samples":None,
            "requests_completed":API_REQUESTS,
            "average_request_latency_seconds":round(API_SECONDS/API_REQUESTS,3) if API_REQUESTS else None,
            "rolling_requests_per_second":round(requests_60s/window_span,3) if window_span else 0.0,
            "downloaded_bytes":API_BYTES,
            "current_disk_usage_bytes":used_bytes,
            "snapshot_raw_bytes":current_raw,
            "filesystem_total_bytes":total_bytes,
            "free_disk_space_bytes":free_bytes,
            "estimated_time_remaining_seconds":round(eta,1) if eta is not None else None,
            "last_success_timestamp":last_success,
            "last_error":last_error,
        }
        atomic(a.root/"progress.json",json.dumps(state,indent=2).encode())
        print("PROGRESS",json.dumps(state,separators=(",",":")),flush=True)
        last_progress=now

    def on_request(path,attempt):
        nonlocal current_request,current_request_attempt
        current_request,current_request_attempt=path,attempt
        progress(force=False,request=path,attempt=attempt)

    def on_month(pid,ym,state,rows_count):
        nonlocal current_pid,current_month,current_month_state,current_month_rows,last_success,last_error
        current_pid,current_month,current_month_state,current_month_rows=pid,ym,state,rows_count
        if state in ("downloaded","reused","recovered"):
            last_success=datetime.now(timezone.utc).isoformat()
        elif state in ("failed","hash_mismatch","invalid_cache"):
            last_error=f"{pid}/{ym}: {state}"
        progress(force=False)

    current_request=current_request_attempt=None
    API_PROGRESS_CALLBACK=on_request
    progress(force=True)
    for position,u in enumerate(ordered,1):
        current_account=u
        current_pid=current_month=current_month_state=None
        current_month_rows=0
        state = "indexed"
        player_id = None
        account_rows = account_months = reused = downloaded = failed = raw_bytes = 0
        if u in permanent:
            state = "PERMANENT_410"
            failed = 1
            failed_accounts += 1
        else:
            try:
                player_id,failed,account_rows,account_months,reused,downloaded,raw_bytes,known_pilot = \
                    fetch_months(rows[u],a.root,a.lo,a.hi,on_month=on_month,known_player_ids=known_player_ids)
                ids.add(player_id)
                unresolved.pop(u,None)
                atomic(unresolved_path,json.dumps(unresolved,indent=2).encode())
                if known_pilot:
                    state="ALREADY_IN_PILOT"
                    known_aliases[u]=player_id
                    atomic(known_path,json.dumps(known_aliases,indent=2).encode())
                    skipped_cached+=1
                elif downloaded==0 and reused>0:
                    skipped_cached += 1
                last_success=datetime.now(timezone.utc).isoformat()
            except GoneError as e:
                state = "PERMANENT_410"
                permanent[u] = {"reason":str(e),"recorded":datetime.now(timezone.utc).isoformat()}
                atomic(permanent_path,json.dumps(permanent,indent=2).encode())
                unresolved.pop(u,None)
                atomic(unresolved_path,json.dumps(unresolved,indent=2).encode())
                failed = 1
                failed_accounts += 1
                last_error=f"{u}: {e}"
            except RateLimitPause:
                processed=position-1
                progress(force=True)
                raise
            except (ValueError,KeyError) as e:
                state = "UNRESOLVED"
                unresolved[u] = {"reason":str(e),"last_attempt":datetime.now(timezone.utc).isoformat()}
                atomic(unresolved_path,json.dumps(unresolved,indent=2).encode())
                print("UNRESOLVED",u,e,flush=True)
                failed_accounts += 1
                last_error=f"{u}: {e}"
        totals["archive_rows"] += account_rows
        totals["archive_months"] += account_months
        totals["reused_months"] += reused
        totals["downloaded_months"] += downloaded
        totals["raw_bytes"] += raw_bytes
        totals["failed_months"] += failed
        processed=position
        elapsed = max(time.monotonic()-started,1e-6)
        speed = API_BYTES/elapsed/1024/1024
        eta = max(0,len(ordered)-position)*(elapsed/position)
        print(u,player_id or "-",state,
              f"accounts={position}/{len(ordered)}",f"unique_players={len(ids)}",
              f"archive_rows={totals['archive_rows']}",f"months={totals['archive_months']}",
              f"downloaded_months={totals['downloaded_months']}",
              f"reused_months={totals['reused_months']}",f"failed_months={totals['failed_months']}",
              f"api_requests={API_REQUESTS}",f"api_MiB={API_BYTES/1024/1024:.1f}",
              f"MiB_s={speed:.3f}",f"eta_min={eta/60:.1f}",flush=True)
        progress(force=True)
    elapsed = max(time.monotonic()-started,1e-6)
    print("distinct indexed players",len(ids),"accounts",len(ordered),"offset",a.offset,
          "total_cohort",len(full_order),"totals",totals,
          "api_requests",API_REQUESTS,"api_MiB",round(API_BYTES/1024/1024,1),
          "elapsed_s",round(elapsed,1),flush=True)
    current_account=None
    progress(force=True)
    API_PROGRESS_CALLBACK=None

if __name__ == "__main__":
    try:
        main()
    except RateLimitPause as e:
        print("PAUSED_429",str(e),"Resume with the same command; successful months are cached.",flush=True)
        raise SystemExit(75)
