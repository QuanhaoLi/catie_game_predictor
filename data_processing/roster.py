"""sources.csv columns: slug,source,expected[,registered]. Optional fallback: lists/<slug>.csv."""
import csv,json,re,sys
from pathlib import Path
from urllib.parse import urlsplit
from data_processing.collect import get,atomic,digest

def participant_names(rows,label):
    if not isinstance(rows,list):
        raise ValueError(("missing participant list",label))
    names = {r["username"].strip().lower() for r in rows}
    if "" in names or len(names)!=len(rows):
        raise ValueError(("empty or duplicate participant",label))
    return names

def complete_roster(event,folder,slug):
    names = participant_names(event.get("players"),slug)
    rounds = event.get("rounds",[])
    if not isinstance(rounds,list):
        raise ValueError(("bad round list",slug))
    expected_rounds = event.get("settings",{}).get("total_rounds")
    if expected_rounds is not None and len(rounds)!=int(expected_rounds):
        raise ValueError(("round count mismatch",slug,len(rounds),expected_rounds))
    round_dir = folder/(slug+"_rounds")
    for number,link in enumerate(rounds,1):
        parsed = urlsplit(link)
        prefix = "/pub/tournament/"+slug+"/"
        if parsed.hostname != "api.chess.com" or not parsed.path.startswith(prefix):
            raise ValueError(("unexpected round URL",slug,link))
        endpoint = parsed.path.removeprefix("/pub/")
        cache = round_dir/(f"{number:02d}.json")
        if not cache.exists():
            atomic(cache,json.dumps(get(endpoint)).encode())
        detail = json.loads(cache.read_text())
        names.update(participant_names(detail.get("players"),endpoint))
    return names

def build(src,folder,out):
    if out.exists():
        raise FileExistsError(out)
    people = {}
    with open(src,encoding="utf-8-sig") as f:
        for ev in csv.DictReader(f):
            slug = ev["slug"]
            if not re.fullmatch("[a-zA-Z0-9_-]+",slug):
                raise ValueError("unsafe or invalid slug")
            alt,cache = folder/(slug+".csv"),folder/(slug+".json")
            if alt.exists():
                with alt.open(encoding="utf-8-sig") as ff:
                    part = list(csv.DictReader(ff))
                names = participant_names(part,"fallback "+slug)
            else:
                if not cache.exists():
                    atomic(cache,json.dumps(get("tournament/"+slug)).encode())
                names = complete_roster(json.loads(cache.read_text()),folder,slug)
            if len(names)!=int(ev["expected"]):
                raise ValueError(("check roster",slug,len(names),ev["expected"]))
            if not alt.exists():
                with alt.open("x",newline="",encoding="utf-8") as ff:
                    w = csv.writer(ff)
                    w.writerow(["username"])
                    w.writerows([u] for u in sorted(names))
            for name in names:
                people.setdefault(name,set()).add(ev["source"])
    if not people:
        raise ValueError("no participants")
    with open(out,"x",newline="") as f:
        w = csv.writer(f)
        w.writerow(["username","sources"])
        for u in sorted(people,key=lambda x:digest(("42|"+x).encode())):
            w.writerow([u,"+".join(sorted(people[u]))])
    print("usernames",len(people))

if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3]))
