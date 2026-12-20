"""Build an independent 2026 Titled Tuesday test pack from public event archives."""
import argparse
import csv
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlsplit
import numpy as np

from data_processing import collect
from data_processing.index_games import index
from data_processing.pack import pack,readbin
from data_processing.rating_history import build_history,build_proxy
from data_processing.pipeline import merge_index

UTC=timezone.utc
ROOT=Path(__file__).resolve().parents[1]

def absolute(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def load_events(path):
    events={}
    with open(path,encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            eid=int(row["event_id"]); slug=urlsplit(row["source_url"]).path.rstrip("/").split("/")[-1]
            if eid in events or not slug: raise ValueError("duplicate or invalid TT event")
            events[eid]={"date":row["event_date"],"split":row["split"],"slug":slug,"source_url":row["source_url"]}
    if not events: raise ValueError("empty 2026 Titled Tuesday catalog")
    return events

def build_participant_rosters(events,root):
    roster_dir=Path(root)/"rosters"; roster_dir.mkdir(parents=True,exist_ok=True)
    people={}; summaries=[]; errors=[]
    for eid,event in events.items():
        slug=event["slug"]
        cache=roster_dir/(str(eid)+".json")
        try:
            if cache.exists(): manifest=json.loads(cache.read_text())
            else:
                profile=collect.get("tournament/"+slug)
                round_urls=profile.get("rounds",[])
                profile_names={str(x.get("username","")).strip().lower()
                    for x in profile.get("players",[]) if x.get("username")}
                manifest={"schema":"tt_roster_v1","event_id":eid,"event_date":event["date"],
                    "slug":slug,"round_urls":round_urls,"profile_players":sorted(profile_names),
                    "round_players":{},"participants":sorted(profile_names)}
                collect.atomic(cache,json.dumps(manifest,ensure_ascii=False).encode())
            profile_names=set(manifest.get("profile_players",[]))
            round_urls=manifest.get("round_urls",[])
            if not isinstance(round_urls,list): raise ValueError("bad round list")
            names=set(profile_names)
            for number,link in enumerate(round_urls,1):
                cached=roster_dir/(f"{eid}-{number:02d}.json")
                if cached.exists():
                    round_names=set(json.loads(cached.read_text()).get("players",[]))
                else:
                    parsed=urlsplit(link)
                    if parsed.hostname!="api.chess.com" or not parsed.path.startswith("/pub/tournament/"+slug+"/"):
                        raise ValueError("unexpected tournament round URL")
                    endpoint=parsed.path.removeprefix("/pub/")
                    detail=collect.get(endpoint)
                    round_rows=detail.get("players",[])
                    if not isinstance(round_rows,list): raise ValueError("round has no player list")
                    round_names={str(x.get("username","")).strip().lower()
                        for x in round_rows if x.get("username")}
                    collect.atomic(cached,json.dumps({"players":sorted(round_names)}).encode())
                names.update(round_names)
                manifest["participants"]=sorted(names)
                manifest.setdefault("round_players",{})[str(number)]=len(round_names)
                collect.atomic(cache,json.dumps(manifest,ensure_ascii=False).encode())
            names=set(manifest.get("participants",names))
            profile_count=len(profile_names)
            summaries.append((eid,event["date"],event["split"],profile_count,len(names),len(round_urls),"complete"))
            for username in names:
                people.setdefault(username,set()).add(str(eid))
            print("TT_ROSTER",eid,event["date"],"players",len(names),"rounds",len(round_urls),flush=True)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            errors.append((eid,str(exc)))
            summaries.append((eid,event["date"],event["split"],0,0,0,"incomplete"))
            print("TT_ROSTER_ERROR",eid,str(exc),flush=True)
    if not people: raise ValueError("no complete 2026 TT participants resolved")
    union=Path(root)/"test_people.csv"
    with union.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(("username","sources"))
        for username in sorted(people): w.writerow((username,"+".join(sorted(people[username]))))
    with (Path(root)/"roster_summary.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(("event_id","event_date","split","profile_player_count","round_union_count","rounds","status")); w.writerows(summaries)
    return union,people,errors

def split_test_accounts(main_db,people,root):
    db=sqlite3.connect(main_db)
    name_map={}
    for pid,username,alias,original,canonical in db.execute("""SELECT pid,username,alias,
        original_username,canonical_username FROM players WHERE coalesce(is_core_player,1)=1"""):
        canonical=(canonical or username or "").strip().lower()
        for name in (username,alias,original,canonical):
            key=str(name or "").strip().lower()
            if not key: continue
            if key not in name_map: name_map[key]=(int(pid),canonical)
            elif name_map[key][0]!=int(pid): name_map[key]=None
    db.close()
    core={}; external={}
    for username,sources in people.items():
        match=name_map.get(username)
        if match:
            pid,canonical=match
            core[username]=(pid,canonical,sources)
        else: external[username]=sources
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    core_path=root/"core_test_people.csv"; external_path=root/"external_test_people.csv"
    with core_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(("username","player_id","canonical_username","sources","cohort_batch"))
        w.writerows((u,pid,canonical,"tt2026:"+sources,"tt2026_core") for u,(pid,canonical,sources) in sorted(core.items()))
    with external_path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(("username","sources","cohort_batch"))
        w.writerows((u,"tt2026:"+sources,"tt2026_external") for u,sources in sorted(external.items()))
    return core_path,len(core),external_path,len(external)

def collect_people(roster,raw_root,lo,hi,years):
    count=max(0,sum(1 for _ in Path(roster).open(encoding="utf-8"))-1)
    if count==0: return
    cmd=[sys.executable,"-u","-m","data_processing.collect",str(roster),str(raw_root),
        "--lo",lo,"--hi",hi,"--years",years,"--limit",str(count)]
    result=subprocess.run(cmd,cwd=ROOT)
    if result.returncode: raise RuntimeError(f"test archive collection paused ({years}, rc={result.returncode})")

def build_event_file(test_db,events,event_file):
    by_id={int(eid):value for eid,value in events.items()}
    rows=[]; counts={eid:0 for eid in by_id}
    db=sqlite3.connect(test_db)
    lo=int(datetime(2026,1,1,tzinfo=UTC).timestamp()); hi=int(datetime(2027,1,1,tzinfo=UTC).timestamp())
    import re
    for gid,tour,start in db.execute("SELECT g,tour,start FROM games WHERE start>=? AND start<? AND tour!='' AND bad='' AND conflict=0 AND yw IN (0,1,2)",(lo,hi)):
        slug=urlsplit(tour).path.rstrip("/").split("/")[-1]
        match=re.search(r"-(\d+)$",slug)
        if not match: continue
        eid=int(match.group(1)); event=by_id.get(eid)
        if not event: continue
        if str(start) and datetime.fromtimestamp(start,UTC).date().isoformat()!=event["date"]:
            # Some games can finish into the next UTC date; tournament identity remains authoritative.
            pass
        rows.append((int(gid),eid,event["split"])); counts[eid]+=1
    db.execute("CREATE TABLE IF NOT EXISTS events(g INTEGER PRIMARY KEY,eid INT,split TEXT)")
    db.executemany("INSERT OR REPLACE INTO events VALUES (?,?,?)",rows); db.commit(); db.close()
    if not rows: raise ValueError("no 2026 TT target games found in test archives")
    event_file=Path(event_file); event_file.parent.mkdir(parents=True,exist_ok=True)
    with event_file.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(("g","eid","split")); w.writerows(rows)
    summary={str(eid):{"event_date":e["date"],"split":e["split"],"targets":counts[eid]}
             for eid,e in by_id.items()}
    return summary

def verify_test_pack(out):
    out=Path(out); metadata=json.loads((out/"pack.json").read_text())
    if metadata.get("rating_policy")!="lagged_both_v1": raise ValueError("2026 test requires lagged-both ratings")
    lo=int(datetime(2026,1,1,tzinfo=UTC).timestamp()); hi=int(datetime(2027,1,1,tzinfo=UTC).timestamp())
    arrays={}
    for name in ("test","seen"):
        path=out/(name+".bin")
        if not path.exists() or not path.stat().st_size:
            arrays[name]=None; continue
        data=readbin(path)
        if not np.isfinite(data["x"]).all() or not np.isin(data["y"],[0,1,2]).all():
            raise ValueError("invalid final-test feature or label "+name)
        if not np.all(data["x"][:,15,2:5]==0): raise ValueError("test target result mask leaked")
        if not np.all((data["t"]>=lo)&(data["t"]<hi)): raise ValueError("test target outside 2026")
        arrays[name]=data
    test_ids=set() if arrays["test"] is None else set(map(int,np.unique(arrays["test"]["g"])))
    seen_ids=set() if arrays["seen"] is None else set(map(int,np.unique(arrays["seen"]["g"])))
    if test_ids&seen_ids: raise ValueError("test and seen event targets overlap")
    return {"status":"PASS","test_views":0 if arrays["test"] is None else len(arrays["test"]),
        "test_unique_games":len(test_ids),"seen_views":0 if arrays["seen"] is None else len(arrays["seen"]),
        "seen_unique_games":len(seen_ids)}

def build_test_dataset(cfg_path):
    cfg=json.loads(absolute(cfg_path).read_text())
    if cfg.get("build_enabled") is False:
        result={"status":"disabled","reason":"TT collection is gated until the training-set run is stopped"}
        print(json.dumps(result),flush=True)
        return result
    main_db=absolute(cfg["main_index"]); raw=absolute(cfg["raw_root"])
    events=load_events(absolute(cfg["events_file"]))
    people_file,people,roster_errors=build_participant_rosters(events,raw)
    core_path,core_count,external_path,external_count=split_test_accounts(main_db,people,raw)
    print("TT_TEST_ROSTER",len(people),"core",core_count,"external",external_count,
          "incomplete_events",len(roster_errors),flush=True)
    collect_people(core_path,raw/"core", "2026-01","2027-01",",".join(cfg["core_account_years"]))
    collect_people(external_path,raw/"external","2025-01","2027-01",",".join(cfg["external_account_years"]))
    test_db=absolute(cfg["test_index"])
    merge_index(main_db,test_db)
    for raw_root,roster in ((raw/"core",core_path),(raw/"external",external_path)):
        if any(raw_root.glob("*/index.json")):
            index(raw_root,test_db,append=True,complete_only=False,finalize=False,cohort=roster,is_core_player=True)
    events_path=raw/"events_2026.csv"
    event_counts=build_event_file(test_db,events,events_path)
    build_history(test_db)
    build_proxy(test_db,"lagged_both_v1",cfg["test_start"],cfg["test_end_exclusive"],events=str(events_path))
    out=absolute(cfg["output_root"])
    if out.exists() and (out/"pack.json").exists():
        print("test pack already complete",out,flush=True)
    else:
        pack(argparse.Namespace(db=str(test_db),out=out,pre=None,events=str(events_path),blocked=None,
            rating_policy="lagged_both_v1",target_split="validation"))
    quality=verify_test_pack(out)
    counts=json.loads((out/"counts.json").read_text())
    def inspect(name):
        path=out/(name+".bin")
        if not path.exists() or not path.stat().st_size: return {"views":0,"unique_games":0,"players":0}
        data=readbin(path)
        return {"views":len(data),"unique_games":len(set(map(int,data["g"]))),
                "players":len(set(map(int,data["pid"])))}
    summary={"dataset_version":"blitz_wdl_v2","rating_policy":"lagged_both_v1",
        "events_total":len(events),"events_incomplete_roster":roster_errors,
        "core_test_people":core_count,"external_test_people":external_count,
        "event_targets":event_counts,"test":inspect("test"),"seen":inspect("seen"),
        "pack_counts":counts,"quality":quality,"test_index_bytes":test_db.stat().st_size,
        "built_at":datetime.now(UTC).isoformat()}
    report=absolute("reports/test-2026-tt-summary.json"); report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    return summary

def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--config",type=Path,default=Path("configs/test_2026_tt.json"))
    args=parser.parse_args(); build_test_dataset(args.config)

if __name__=="__main__": main()
