"""Training-period diagnostic, never a source of features."""
import sqlite3,sys,collections
from data_processing.index_games import stamp
db=sqlite3.connect(sys.argv[1])
a,b=stamp("2025-01"),stamp("2025-11")
pairs=collections.Counter()
checks=collections.Counter()
for pid, in db.execute("SELECT pid FROM spans WHERE pid NOT IN (SELECT pid FROM gaps)"):
    prev=None
    for row in db.execute("""SELECT side,start,finish,yw,jw,jb,hw,hb,rated,bad,conflict
        FROM owners JOIN games USING(g) WHERE pid=? AND start>=? AND finish<?
        ORDER BY finish,g""",(pid,a,b)):
        side,t,end,y,jw,jb,hw,hb,rated,bad,conflict=row
        cur=(end,2-y if side else y, jb if side else jw, hb if side else hw)
        if not rated or bad or conflict or not cur[2] or not cur[3]:
            prev=None
            continue
        if prev and prev[0]<t:
            pairs["total"]+=1
            pairs["header_eq_current_json"]+=int(cur[3]==cur[2])
            pairs["header_eq_prior_json"]+=int(cur[3]==prev[2])
            for src,k in (("json",2),("pgn",3)):
                delta=cur[k]-prev[k]
                for at,y0 in (("prior",prev[1]),("current",cur[1])):
                    if y0==1: continue
                    checks[src,at,"total"]+=1
                    checks[src,at,"matches"]+=int(delta*(1-y0)>0)
        prev=cur
print(dict(pairs))
for src in ("json","pgn"):
    for at in ("prior","current"):
        n=checks[src,at,"total"]
        print(src,at,n,checks[src,at,"matches"]/n if n else None)
