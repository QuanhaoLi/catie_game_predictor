"""Build an event membership file independent of scores and rating thresholds."""
import csv,sqlite3,sys
from urllib.parse import urlsplit

db=sqlite3.connect(sys.argv[1])
spec={}
with open(sys.argv[2],encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        s=r["slug"]
        if s in spec or r["split"] not in ("valid","test","seen"):
            raise ValueError(s)
        spec[s]=r
observed={s:set() for s in spec}
for g,url in db.execute("SELECT g,tour FROM games WHERE tour!=''"):
    slug=urlsplit(url).path.rstrip("/").split("/")[-1]
    if slug in observed:
        observed[slug].add(g)
out=[]
used=set()
for slug,r in spec.items():
    ids=observed[slug]
    if r.get("verified_ids"):
        with open(r["verified_ids"]) as f:
            ref={int(x.strip()) for x in f if x.strip()}
        if not ids.issubset(ref):
            raise ValueError(("conflicting membership",slug))
        ids=ref
    expected=int(r["expected_games"])
    if expected<=0 or len(ids)!=expected or used & ids:
        raise ValueError(("reconcile",slug,len(ids),expected))
    used |= ids
    out.extend((g,int(r["eid"]),r["split"]) for g in sorted(ids))
if not out:
    raise ValueError("no games")
with open(sys.argv[3],"x",newline="") as f:
    w=csv.writer(f)
    w.writerow(["g","eid","split"])
    w.writerows(out)
