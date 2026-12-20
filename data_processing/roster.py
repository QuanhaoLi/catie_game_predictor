"""sources.csv columns: slug,source,expected. Optional fallback: lists/<slug>.csv."""
import csv,json,re,sys
from pathlib import Path
from data_processing.collect import get,atomic,digest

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
            else:
                if not cache.exists():
                    atomic(cache,json.dumps(get("tournament/"+slug)).encode())
                part = json.loads(cache.read_text())["players"]
            names = {r["username"].strip().lower() for r in part}
            if "" in names or len(names)!=int(ev["expected"]) or len(names)!=len(part):
                raise ValueError(("check roster",slug,len(part),len(names),ev["expected"]))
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
