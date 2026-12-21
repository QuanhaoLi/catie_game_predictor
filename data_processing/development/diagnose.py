"""Training-period rating-header diagnostic; never a feature source."""
import argparse
import collections
import sqlite3
from pathlib import Path

from data_processing.index_games import stamp


def diagnose(db_path):
    db_path=Path(db_path).resolve()
    db=sqlite3.connect(db_path.as_uri()+"?mode=ro",uri=True)
    a,b=stamp("2025-01"),stamp("2025-11")
    pairs=collections.Counter()
    checks=collections.Counter()
    for (pid,) in db.execute("SELECT pid FROM spans WHERE pid NOT IN (SELECT pid FROM gaps)"):
        previous=None
        for row in db.execute("""SELECT side,start,finish,yw,jw,jb,hw,hb,rated,bad,conflict
            FROM owners JOIN games USING(g) WHERE pid=? AND start>=? AND finish<?
            ORDER BY finish,g""",(pid,a,b)):
            side,start,end,y,jw,jb,hw,hb,rated,bad,conflict=row
            current=(end,2-y if side else y,jb if side else jw,hb if side else hw)
            if not rated or bad or conflict or not current[2] or not current[3]:
                previous=None
                continue
            if previous and previous[0]<start:
                pairs["total"]+=1
                pairs["header_eq_current_json"]+=int(current[3]==current[2])
                pairs["header_eq_prior_json"]+=int(current[3]==previous[2])
                for source,column in (("json",2),("pgn",3)):
                    delta=current[column]-previous[column]
                    for at,result in (("prior",previous[1]),("current",current[1])):
                        if result==1: continue
                        checks[source,at,"total"]+=1
                        checks[source,at,"matches"]+=int(delta*(1-result)>0)
            previous=current
    db.close()
    print(dict(pairs))
    for source in ("json","pgn"):
        for at in ("prior","current"):
            n=checks[source,at,"total"]
            print(source,at,n,checks[source,at,"matches"]/n if n else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db",type=Path)
    diagnose(parser.parse_args().db)


if __name__=="__main__": main()
