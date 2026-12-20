"""Serial PubAPI reader. Inputs are public event identifiers or verified usernames."""
import argparse, csv, gzip, hashlib, json, os, random, re, time
from pathlib import Path
from urllib.parse import quote, urlparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import requests

API = "https://api.chess.com/pub/"
def digest(b):
    return hashlib.sha256(b).hexdigest()

def atomic(p, b):
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + ".part")
    q.write_bytes(b)
    q.replace(p)

def get(path):
    headers = {"User-Agent": "BlitzWDL/1.0 (" + os.environ["CHESS_CONTACT"] + ")"}
    for i in range(6):
        time.sleep(0.4)
        delay = 2**i + random.random()
        try:
            r = requests.get(API + path, headers=headers, timeout=(10, 60))
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403):
                raise SystemExit(f"HTTP {r.status_code}: stop and check access")
            if r.status_code == 429:
                retry = r.headers.get("Retry-After", "60")
                try:
                    wait = int(retry)
                except ValueError:
                    wait = parsedate_to_datetime(retry).timestamp() - time.time()
                delay = max(60, delay, wait)
                if i == 5:
                    raise SystemExit("429 persists, stop this reader")
            elif r.status_code < 500:
                raise ValueError(f"{path} HTTP {r.status_code}")
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.JSONDecodeError):
            pass
        time.sleep(delay)
    raise ValueError(f"{path}: retries exhausted")

def fetch_months(row, root, lo, hi):
    name = row["username"].strip().lower()
    info = get("player/" + quote(name, safe=""))
    pid = int(info["player_id"])
    if row.get("player_id") and int(row["player_id"]) != pid:
        raise ValueError("identity mismatch " + name)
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
    months = {}
    for ym in sorted(avail):
        p = home / (ym + ".json.gz")
        prior = old.get("months", {}).get(ym, {})
        if p.exists() and digest(p.read_bytes()) == prior.get("sha256"):
            months[ym] = prior
            continue
        try:
            doc = get(prefix + ym.replace("-", "/"))
            if not isinstance(doc.get("games"), list):
                raise ValueError("missing games array")
            b = gzip.compress(json.dumps(doc, separators=(",",":")).encode(), mtime=0)
            atomic(p, b)
            months[ym] = {"sha256": digest(b), "games": len(doc["games"])}
        except (ValueError, KeyError) as e:
            months[ym] = {"error": str(e)}
    record = dict(pid=pid, username=canonical, alias=name, lo=lo, hi=hi, months=months,
                  retrieved=datetime.now(timezone.utc).isoformat())
    atomic(marker, json.dumps(record, indent=2).encode())
    return pid, sum("error" in x for x in months.values())

def main():
    p = argparse.ArgumentParser()
    p.add_argument("roster")
    p.add_argument("root", type=Path)
    p.add_argument("--lo", default="2024-01")
    p.add_argument("--hi", default="2026-01")
    p.add_argument("--limit", type=int, default=500)
    a = p.parse_args()
    if not os.environ.get("CHESS_CONTACT"):
        p.error("set CHESS_CONTACT to a real contact")
    if a.lo >= a.hi or a.limit < 1:
        p.error("check dates or limit")
    rows = {}
    with open(a.roster, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            u = r["username"].strip().lower()
            if not u or any(c.isspace() for c in u):
                raise ValueError("bad username")
            if u in rows and rows[u].get("player_id") != r.get("player_id"):
                raise ValueError("conflicting ids")
            rows[u] = r
    ids = set()
    for u in sorted(rows, key=lambda x: digest(("42|" + x).encode()))[:a.limit]:
        try:
            pid, failed = fetch_months(rows[u], a.root, a.lo, a.hi)
            print(u, pid, "duplicate" if pid in ids else "indexed", "gaps", failed, flush=True)
            ids.add(pid)
        except (ValueError, KeyError) as e:
            print("UNRESOLVED", u, e, flush=True)
    print("distinct indexed players",len(ids))

if __name__ == "__main__":
    main()
