"""Unified, resumable command line for the v2 dataset pipeline."""
import argparse, csv, fcntl, hashlib, json, re, shutil, sqlite3, subprocess, sys, tempfile, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from data_processing.collect import digest
from data_processing.index_games import index
from data_processing.pack import pack, readbin
from data_processing.rating_history import audit_proxy_error, build_history, build_proxy
from data_processing.subsets import build as build_subsets

ROOT=Path(__file__).resolve().parents[1]

def absolute(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def file_sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def load_config(path):
    cfg=json.loads(absolute(path).read_text())
    if cfg.get("dataset_version")!="blitz_wdl_v2" or int(cfg.get("seed",0))!=42:
        raise ValueError("unsupported dataset configuration")
    return cfg

def selected_shard(cfg,name):
    for shard in cfg["cohort_shards"]:
        if shard["name"]==name:
            return shard
    raise ValueError("unknown cohort shard "+name)

def collector_command(cfg,shard,years="2025"):
    command=[sys.executable,"-u","-m","data_processing.collect",
            str(absolute(cfg["cohort_file"])),str(absolute(shard["raw_root"])),
            "--lo",cfg["archive_start"],"--hi",cfg["archive_end_exclusive"],
            "--offset",str(shard["offset"]),"--limit",str(shard["limit"]),"--years",years]
    known=cfg.get("known_player_ids_file")
    if known:
        command.extend(("--known-player-ids",str(absolute(known))))
    return command

def validate_manifests(raw_root,allow_incomplete=True):
    root=Path(raw_root)
    errors=[]; accounts=complete=incomplete=months=verified=failed=0
    if not root.exists():
        return {"accounts":0,"complete_accounts":0,"incomplete_accounts":0,
                "manifest_months":0,"verified_month_files":0,"failed_or_permanent_months":0,"errors":[]}
    for marker in sorted(root.glob("*/index.json")):
        accounts+=1
        try:
            info=json.loads(marker.read_text())
            status=info.get("status","complete")
            if status in ("complete","complete_with_410"):
                complete+=1
            else:
                incomplete+=1
                if not allow_incomplete:
                    errors.append((str(marker),"incomplete status "+status))
            for ym,meta in info.get("months",{}).items():
                months+=1
                if meta.get("permanent") or "error" in meta:
                    failed+=1
                    continue
                p=marker.parent/(ym+".json.gz")
                if not p.exists():
                    errors.append((str(p),"manifest file missing")); continue
                if digest(p.read_bytes())!=meta.get("sha256"):
                    errors.append((str(p),"sha256 mismatch")); continue
                import gzip
                import json as json_module
                doc=json_module.loads(gzip.decompress(p.read_bytes()))
                if len(doc.get("games",[]))!=meta.get("games"):
                    errors.append((str(p),"row count mismatch")); continue
                verified+=1
        except Exception as e:
            errors.append((str(marker),str(e)))
    result={"accounts":accounts,"complete_accounts":complete,"incomplete_accounts":incomplete,
            "manifest_months":months,"verified_month_files":verified,
            "failed_or_permanent_months":failed,"errors":errors}
    print(json.dumps(result,indent=2))
    if errors:
        raise ValueError(f"manifest validation found {len(errors)} errors")
    return result

def manifest_counts(raw_root):
    root=Path(raw_root)
    accounts=complete=incomplete=months=verified=failed=0
    if not root.exists():
        return {"accounts":0,"complete_accounts":0,"incomplete_accounts":0,
                "manifest_months":0,"verified_month_files":0,"failed_or_permanent_months":0}
    for marker in root.glob("*/index.json"):
        accounts+=1
        info=json.loads(marker.read_text())
        if info.get("status","complete") in ("complete","complete_with_410"):
            complete+=1
        else:
            incomplete+=1
        for meta in info.get("months",{}).values():
            months+=1
            if "sha256" in meta: verified+=1
            elif "error" in meta: failed+=1
    return {"accounts":accounts,"complete_accounts":complete,"incomplete_accounts":incomplete,
            "manifest_months":months,"verified_month_files":verified,"failed_or_permanent_months":failed}

def merge_index(source,dest):
    source,dest=Path(source),Path(dest)
    if not source.exists():
        raise FileNotFoundError(source)
    if source.resolve()==dest.resolve():
        return
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,dest)
        print("seeded core index from pilot",source,"bytes",dest.stat().st_size,flush=True)
        return
    db=sqlite3.connect(dest)
    db.execute("ATTACH DATABASE ? AS shard",(str(source.resolve()),))
    tables=("players","games","owners","gaps","spans","archive_manifest","archive_membership",
            "pre","blocked","events","rating_history","dataset_samples","missing_opponent_ratings",
            "download_queue")
    with db:
        for table in tables:
            main_cols=[r[1] for r in db.execute("PRAGMA main.table_info("+table+")")]
            shard_cols=[r[1] for r in db.execute("PRAGMA shard.table_info("+table+")")]
            if not main_cols and shard_cols:
                ddl=db.execute("SELECT sql FROM shard.sqlite_master WHERE type='table' AND name=?",(table,)).fetchone()
                if ddl and ddl[0]:
                    db.execute(ddl[0].replace("CREATE TABLE ","CREATE TABLE main.",1))
                    main_cols=[r[1] for r in db.execute("PRAGMA main.table_info("+table+")")]
            if not main_cols or not shard_cols:
                continue
            cols=[c for c in main_cols if c in shard_cols]
            names=",".join('"'+c+'"' for c in cols)
            db.execute(f"INSERT OR IGNORE INTO main.{table} ({names}) SELECT {names} FROM shard.{table}")
        if (db.execute("PRAGMA main.table_info(games)").fetchall()
            and db.execute("PRAGMA shard.table_info(games)").fetchall()):
            db.execute("""UPDATE main.games SET conflict=1 WHERE g IN (
              SELECT m.g FROM main.games m JOIN shard.games s ON s.g=m.g
              WHERE m.wn IS NOT s.wn OR m.bn IS NOT s.bn OR m.start IS NOT s.start
                 OR m.finish IS NOT s.finish OR m.base IS NOT s.base OR m.inc IS NOT s.inc
                 OR m.yw IS NOT s.yw OR m.jw IS NOT s.jw OR m.jb IS NOT s.jb
                 OR m.rated IS NOT s.rated OR m.tour IS NOT s.tour)""")
    db.execute("DETACH DATABASE shard")
    db.close()
    print("merged index shard",source,flush=True)

def index_once(cfg,shard_name,append=True,finalize=False):
    shard=selected_shard(cfg,shard_name)
    raw=absolute(shard["raw_root"])
    if not any(raw.glob("*/index.json")):
        return False
    index(raw,absolute(cfg.get("core_index","indexes/games.sqlite")),append=append,
          complete_only=True,finalize=finalize,cohort=absolute(cfg["cohort_file"]))
    return True

def pack_one(db,out,policy,target_split,events=None):
    out=Path(out)
    if out.exists():
        if (out/"pack.json").exists():
            print("pack already complete",out,flush=True)
            return
        raise FileExistsError("incomplete output exists: "+str(out))
    pack(argparse.Namespace(db=str(db),out=out,pre=None,events=events,blocked=None,
                            rating_policy=policy,target_split=target_split))

def build_titled_tuesday_events(db_path,events_path,opponent_roster_path):
    """Freeze Nov-Dec 2025 Titled Tuesday targets and external opponents."""
    db=sqlite3.connect(db_path)
    lo=int(datetime(2025,11,1,tzinfo=timezone.utc).timestamp())
    hi=int(datetime(2026,1,1,tzinfo=timezone.utc).timestamp())
    events=db.execute("""SELECT g,tour FROM games
        WHERE start>=? AND start<? AND lower(tour) LIKE '%titled-tuesday%'
          AND bad='' AND conflict=0 AND yw IN (0,1,2) ORDER BY start,g""",(lo,hi)).fetchall()
    if not events:
        db.close()
        raise ValueError("no Nov-Dec 2025 Titled Tuesday archive targets found")
    event_rows=[]
    for g,tour in events:
        match=re.search(r"(\d+)/?$",tour or "")
        event_rows.append((int(g),int(match.group(1)) if match else int(g),"valid"))
    events_path=Path(events_path)
    events_path.parent.mkdir(parents=True,exist_ok=True)
    with events_path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(("g","eid","split")); writer.writerows(event_rows)
    db.execute("CREATE TABLE IF NOT EXISTS events(g INTEGER PRIMARY KEY,eid INT,split TEXT)")
    db.executemany("INSERT OR REPLACE INTO events VALUES (?,?,?)",event_rows)
    db.commit()

    core_names={str(name).strip().lower() for (name,) in db.execute(
        "SELECT username FROM players WHERE coalesce(is_core_player,1)=1 UNION "
        "SELECT alias FROM players WHERE coalesce(is_core_player,1)=1") if name}
    opponents=set()
    event_ids=[g for g,_,_ in event_rows]
    for g in event_ids:
        wn,bn=db.execute("SELECT wn,bn FROM games WHERE g=?",(g,)).fetchone()
        sides={int(side) for (side,) in db.execute("SELECT side FROM owners WHERE g=?",(g,))}
        if 0 in sides and bn.lower() not in core_names: opponents.add(bn.lower())
        if 1 in sides and wn.lower() not in core_names: opponents.add(wn.lower())
    db.close()
    opponent_roster_path=Path(opponent_roster_path)
    opponent_roster_path.parent.mkdir(parents=True,exist_ok=True)
    with opponent_roster_path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(("username","sources","cohort_batch"))
        writer.writerows((u,"titled_tuesday_validation","validation_supplement") for u in sorted(opponents))
    print("titled_tuesday_validation_events",len(event_rows),"external_opponents",len(opponents),flush=True)
    return len(event_rows),len(opponents)

def build_dataset_packs(cfg):
    db=absolute(cfg.get("core_index","indexes/games.sqlite"))
    base=absolute("datasets/blitz_wdl_v2")
    base.mkdir(parents=True,exist_ok=True)
    events_path=absolute("raw/validation_tt/events_2025.csv")
    opponent_roster=absolute("raw/validation_tt/opponents.csv")
    if not events_path.exists():
        build_titled_tuesday_events(db,events_path,opponent_roster)
    pack_one(db,base/"development"/"train","mixed_rating_proxy_v1","development")
    pack_one(db,base/"development"/"validation","lagged_both_v1","validation")
    pack_one(db,base/"development"/"validation_titled_tuesday","lagged_both_v1","validation",str(events_path))
    pack_one(db,base/"final_train","mixed_rating_proxy_v1","full2024_2025")
    subset_root=base/"subsets"
    subset_root.mkdir(parents=True,exist_ok=True)
    for label,path in (("development",base/"development"/"train"/"train.bin"),
                       ("final_train",base/"final_train"/"train.bin")):
        out=subset_root/label
        if path.exists() and not out.exists():
            build_subsets(path,out,cfg["seed"])
    schema={"dataset_version":"blitz_wdl_v2","shape":[16,7],"dtype":"float32",
        "columns":["elo_diff","elo_mean","win","draw","loss","base_seconds","increment_seconds"],
        "history_tokens":15,"target_token":15,"target_result_mask":[0,0,0],
        "history_rating_source":"historical_game_json_postgame",
        "target_rating_policies":{"train":"mixed_rating_proxy_v1","validation":"lagged_both_v1"},
        "label_order":["win","draw","loss"],"side_order":["white","black"]}
    (base/"feature_schema.json").write_text(json.dumps(schema,indent=2)+"\n")
    cfg_blob=json.dumps(cfg,sort_keys=True,separators=(",",":"))
    code_hash=hashlib.sha256()
    for rel in ("data_processing/collect.py","data_processing/index_games.py",
                "data_processing/rating_history.py","data_processing/pack.py","data_processing/pipeline.py"):
        code_hash.update(absolute(rel).read_bytes())
    rev=subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,capture_output=True).stdout.strip() or None
    metadata={"dataset_version":"blitz_wdl_v2","config_sha256":hashlib.sha256(cfg_blob.encode()).hexdigest(),
        "code_sha256":code_hash.hexdigest(),"git_commit":rev,"seed":cfg["seed"],
        "target_usable_games":cfg["target_usable_games"],"train_policy":"mixed_rating_proxy_v1",
        "validation_policy":"lagged_both_v1","built_at":datetime.now(timezone.utc).isoformat(),"files":{}}
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name!="metadata.json" and p.suffix in (".bin",".npy",".json"):
            metadata["files"][str(p.relative_to(base))]={"bytes":p.stat().st_size,"sha256":file_sha256(p)}
    metadata["raw_manifest_hashes"]={}
    for root in (absolute("raw/pilot"),absolute("raw/core_remaining"),absolute("raw/validation_tt/opponents")):
        if root.exists():
            for p in sorted(root.glob("*/index.json")):
                metadata["raw_manifest_hashes"][str(p.relative_to(ROOT))]=file_sha256(p)
    (base/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")

def build_outputs(cfg):
    db=absolute(cfg.get("core_index","indexes/games.sqlite"))
    build_history(db)
    build_proxy(db,"lagged_both_v1",cfg["train_start"],cfg["train_end_exclusive"])
    build_proxy(db,"mixed_rating_proxy_v1",cfg["final_train_start"],cfg["final_train_end_exclusive"])
    build_proxy(db,"lagged_both_v1",cfg["validation_start"],cfg["validation_end_exclusive"])
    audit_proxy_error(db,cfg["train_start"],cfg["train_end_exclusive"],absolute("reports/ratings"))
    build_dataset_packs(cfg)

def build_proxy_data(cfg,db=None):
    db=Path(db or absolute(cfg.get("core_index","indexes/games.sqlite")))
    build_history(db)
    build_proxy(db,"lagged_both_v1",cfg["train_start"],cfg["train_end_exclusive"])
    build_proxy(db,"mixed_rating_proxy_v1",cfg["final_train_start"],cfg["final_train_end_exclusive"])
    build_proxy(db,"lagged_both_v1",cfg["validation_start"],cfg["validation_end_exclusive"])
    audit_proxy_error(db,cfg["train_start"],cfg["train_end_exclusive"],absolute("reports/ratings"))

def probe_final_train(cfg,db):
    base=absolute("datasets/blitz_wdl_v2")
    final=base/"final_train"
    if final.exists() and (final/"pack.json").exists():
        data=readbin(final/"train.bin")
        count=len(np.unique(data["g"]))
        lo=int(datetime(2025,1,1,tzinfo=timezone.utc).timestamp())
        hi=int(datetime(2026,1,1,tzinfo=timezone.utc).timestamp())
        target_2025=len(np.unique(data["g"][(data["t"]>=lo)&(data["t"]<hi)]))
        return count,final,target_2025
    with tempfile.TemporaryDirectory(prefix=".scale-probe-",dir=base) as tmp:
        out=Path(tmp)/"final_train"
        pack(argparse.Namespace(db=str(db),out=out,pre=None,events=None,blocked=None,
            rating_policy="mixed_rating_proxy_v1",target_split="full2024_2025"))
        data=readbin(out/"train.bin")
        count=len(np.unique(data["g"]))
        lo=int(datetime(2025,1,1,tzinfo=timezone.utc).timestamp())
        hi=int(datetime(2026,1,1,tzinfo=timezone.utc).timestamp())
        target_2025=len(np.unique(data["g"][(data["t"]>=lo)&(data["t"]<hi)]))
        del data
        return count,None,target_2025

def expansion_roster(db,root,batch_no,batch_size):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    output=root/f"batch_{batch_no:03d}.csv"
    if output.exists(): return output,sum(1 for _ in output.open(encoding="utf-8"))-1
    c=sqlite3.connect(db)
    core_names={str(name).strip().lower() for (name,) in c.execute(
        "SELECT username FROM players WHERE coalesce(is_core_player,1)=1 UNION "
        "SELECT alias FROM players WHERE coalesce(is_core_player,1)=1") if name}
    lo=int(datetime(2024,1,1,tzinfo=timezone.utc).timestamp())
    hi=int(datetime(2025,1,1,tzinfo=timezone.utc).timestamp())
    opponents={str(name).strip().lower() for (name,) in c.execute("""SELECT DISTINCT
        CASE WHEN o.side=0 THEN z.bn ELSE z.wn END
        FROM owners o JOIN games z ON z.g=o.g JOIN players p ON p.pid=o.pid
        WHERE coalesce(p.is_core_player,1)=1 AND z.start>=? AND z.start<?
          AND z.start>0 AND z.bad='' AND z.conflict=0""",(lo,hi)) if name}
    c.close()
    already=set()
    for old in sorted(root.glob("batch_*.csv")):
        with old.open(encoding="utf-8-sig") as f:
            already.update(r["username"].strip().lower() for r in csv.DictReader(f))
    ordered=sorted((u for u in opponents if u not in core_names and u not in already),
                   key=lambda u:digest(("42|"+u).encode()))[:batch_size]
    with output.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(("username","sources","cohort_batch"))
        writer.writerows((u,"2024_core_game_opponents",f"extension_{batch_no:03d}") for u in ordered)
    return output,len(ordered)

def ensure_target_scale(cfg,db,raw_root):
    """Automatically add bounded opponent batches if the frozen cohort is short."""
    target=int(cfg["target_usable_games"])
    base=absolute("datasets/blitz_wdl_v2"); base.mkdir(parents=True,exist_ok=True)
    final=base/"final_train"
    if final.exists() and (final/"pack.json").exists():
        count,_,target_2025=probe_final_train(cfg,db)
        if target_2025>=target: return count
        raise FileExistsError("existing final_train is below target; preserve it before rebuilding")
    roster_root=absolute("raw/cohort_extensions")
    state_path=roster_root/"expansion_state.json"
    state=json.loads(state_path.read_text()) if state_path.exists() else {"batches":[]}
    max_batches=int(cfg.get("max_expansion_batches",2))
    count,promoted,target_2025=probe_final_train(cfg,db)
    print("usable target games by year",count,"total;",target_2025,"from 2025; 2025 target",target,flush=True)
    batch_no=max([int(x) for x in state.get("batches",[])] or [0])+1
    while target_2025<target and batch_no<=max_batches:
        batch_size=int(cfg.get("expansion_batch_size",1000))
        roster,names=expansion_roster(db,roster_root,batch_no,batch_size)
        if names<=0:
            print("no more eligible 2024 core-game opponents for expansion",flush=True)
            break
        known=roster_root/"known-player-ids.txt"
        c=sqlite3.connect(db)
        ids=[str(row[0]) for row in c.execute("SELECT pid FROM players WHERE coalesce(is_core_player,1)=1")]
        c.close()
        known.write_text("\n".join(ids)+"\n",encoding="utf-8")
        raw=absolute(f"raw/cohort_extensions/batch_{batch_no:03d}")
        cmd=[sys.executable,"-u","-m","data_processing.collect",str(roster),str(raw),
            "--lo",cfg["archive_start"],"--hi",cfg["archive_end_exclusive"],"--offset","0",
            "--limit",str(names),"--known-player-ids",str(known)]
        rc=subprocess.run(cmd,cwd=ROOT).returncode
        if any(raw.glob("*/index.json")):
            index(raw,db,append=True,complete_only=True,finalize=True,cohort=roster)
        if rc: raise RuntimeError(f"expansion batch {batch_no} paused with collector status {rc}")
        state.setdefault("batches",[]).append(batch_no)
        state["updated_at"]=datetime.now(timezone.utc).isoformat()
        state["last_batch_names"]=names
        state_path.write_text(json.dumps(state,indent=2)+"\n")
        build_history(db)
        build_proxy(db,"mixed_rating_proxy_v1",cfg["final_train_start"],cfg["final_train_end_exclusive"])
        count,_,target_2025=probe_final_train(cfg,db)
        print("after expansion batch",batch_no,"usable_2025_unique_games",target_2025,"target",target,
              "all_years",count,flush=True)
        batch_no+=1
    if promoted is None:
        with tempfile.TemporaryDirectory(prefix=".scale-promote-",dir=base) as tmp:
            out=Path(tmp)/"final_train"
            pack(argparse.Namespace(db=str(db),out=out,pre=None,events=None,blocked=None,
                rating_policy="mixed_rating_proxy_v1",target_split="full2024_2025"))
            data=readbin(out/"train.bin")
            count=len(np.unique(data["g"]))
            lo=int(datetime(2025,1,1,tzinfo=timezone.utc).timestamp())
            hi=int(datetime(2026,1,1,tzinfo=timezone.utc).timestamp())
            target_2025=len(np.unique(data["g"][(data["t"]>=lo)&(data["t"]<hi)]))
            del data
            final.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(out),str(final))
    if target_2025<target:
        state["target_shortfall_2025"]=target-target_2025
        state["updated_at"]=datetime.now(timezone.utc).isoformat()
        state_path.write_text(json.dumps(state,indent=2)+"\n")
        print("2025 target still short after configured expansion batches",target_2025,"of",target,
              "all_years",count,flush=True)
    return count

def report_dataset(cfg):
    db=absolute(cfg.get("core_index","indexes/games.sqlite"))
    c=sqlite3.connect(db)
    counts={}
    for table in ("players","games","owners","gaps","archive_manifest","rating_history",
                  "pre","dataset_samples","missing_opponent_ratings","download_queue"):
        try: counts[table]=c.execute("SELECT count(*) FROM "+table).fetchone()[0]
        except sqlite3.Error: counts[table]=None
    counts["rated_games"],counts["unrated_games"]=c.execute(
        "SELECT sum(rated=1),sum(rated=0) FROM games").fetchone()
    counts["core_players"]=c.execute("SELECT count(*) FROM players WHERE coalesce(is_core_player,1)=1").fetchone()[0]
    counts["validation_supplement_players"]=c.execute("SELECT count(*) FROM players WHERE is_core_player=0").fetchone()[0]
    counts["successful_archive_months"]=c.execute("SELECT count(*) FROM archive_manifest WHERE status='downloaded'").fetchone()[0]
    counts["failed_or_permanent_archive_months"]=c.execute("SELECT count(*) FROM archive_manifest WHERE status IN ('error','permanent_410')").fetchone()[0]
    for label,policy,lo,hi in (("development_train","mixed_rating_proxy_v1",cfg["train_start"],cfg["train_end_exclusive"]),
                              ("full_2024_2025_train","mixed_rating_proxy_v1",cfg["final_train_start"],cfg["final_train_end_exclusive"]),
                              ("validation","lagged_both_v1",cfg["validation_start"],cfg["validation_end_exclusive"])):
        a,b=map(lambda v:int(datetime.fromisoformat(v.replace("Z","+00:00")).timestamp()),(lo,hi))
        counts[label+"_ready_views"]=c.execute("SELECT count(*) FROM dataset_samples WHERE policy=? AND status='ready' AND g IN (SELECT g FROM games WHERE start>=? AND start<?)",(policy,a,b)).fetchone()[0]
        counts[label+"_unique_games"]=c.execute("SELECT count(DISTINCT g) FROM dataset_samples WHERE policy=? AND status='ready' AND g IN (SELECT g FROM games WHERE start>=? AND start<?)",(policy,a,b)).fetchone()[0]
    counts["validation_titled_tuesday_targets"]=c.execute("SELECT count(*) FROM events WHERE split='valid'").fetchone()[0]
    counts["expansion_players"]=c.execute("SELECT count(*) FROM players WHERE coalesce(is_core_player,1)=1 AND cohort_batch LIKE 'extension_%'").fetchone()[0]
    counts["database_bytes"]=db.stat().st_size
    c.close()
    names_path=absolute(cfg["cohort_file"])
    with names_path.open(encoding="utf-8-sig") as f:
        counts["candidate_usernames"]=sum(1 for _ in f)-1
    base=absolute("datasets/blitz_wdl_v2")
    packs={}
    for p in base.glob("**/counts.json"):
        packs[str(p.relative_to(ROOT))]=json.loads(p.read_text())
    raw_bytes=0
    for root in (absolute("raw/pilot"),absolute("raw/core_remaining"),absolute("raw/validation_tt")):
        if root.exists(): raw_bytes+=sum(f.stat().st_size for f in root.rglob("*") if f.is_file())
    counts["raw_archive_bytes"]=raw_bytes
    counts["dataset_pack_bytes"]=sum(f.stat().st_size for f in base.rglob("*") if f.is_file()) if base.exists() else 0
    year_rows=[]
    for label,path in (("development_train",base/"development"/"train"/"train.bin"),
                       ("final_train",base/"final_train"/"train.bin")):
        if path.exists() and path.stat().st_size:
            for year,views,games,players in year_contributions(path):
                year_rows.append((label,year,views,games,players))
    if year_rows:
        out_csv=absolute("reports/year-contributions.csv"); out_csv.parent.mkdir(parents=True,exist_ok=True)
        with out_csv.open("w",newline="",encoding="utf-8") as f:
            writer=csv.writer(f); writer.writerow(("split","target_year","views","unique_games","players")); writer.writerows(year_rows)
        for label,year,views,games,players in year_rows:
            counts[f"{label}_{year}_views"]=views
            counts[f"{label}_{year}_unique_games"]=games
            counts[f"{label}_{year}_players"]=players
    final_bin=base/"final_train"/"train.bin"
    if final_bin.exists() and final_bin.stat().st_size:
        counts["final_train_packed_unique_games"]=write_rating_distribution(
            final_bin,absolute("reports/rating-distribution.csv"))
    counts["target_goal_met"]=counts.get("final_train_2025_unique_games",0)>=int(cfg["target_usable_games"])
    test_report=absolute("reports/test-2026-tt-summary.json")
    if test_report.exists():
        test_info=json.loads(test_report.read_text())
        counts["final_test_2026_tt_games"]=test_info.get("test",{}).get("unique_games",0)
        counts["final_test_2026_tt_views"]=test_info.get("test",{}).get("views",0)
        counts["seen_2026_tt_games"]=test_info.get("seen",{}).get("unique_games",0)
        counts["final_test_events"]=test_info.get("events_total",0)
    else:
        counts["final_test_status"]="pending event-specific ingestion"
    summary={"dataset_version":cfg["dataset_version"],"seed":cfg["seed"],
             "target_usable_games":cfg["target_usable_games"],"counts":counts,"packs":packs,
             "built_at":datetime.now(timezone.utc).isoformat()}
    out=absolute("reports/dataset-v2-summary.json")
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(summary,indent=2))
    md=["# Dataset v2 summary","",f"Built at: {summary['built_at']}","",
        "| Measure | Count |","|---|---:|"]
    md.extend(f"| {k} | {v if v is not None else 'N/A'} |" for k,v in counts.items())
    md.extend(["","Training uses `mixed_rating_proxy_v1`; validation and the 2026 Titled Tuesday test use `lagged_both_v1`.",
               "The mixed training proxy can have target-outcome-linked rating error; see the rating audit.",
               "No formal GPU model training is performed by this data build."])
    absolute("reports/dataset-v2-summary.md").write_text("\n".join(md)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    return summary

def year_contributions(path):
    data=readbin(path)
    result=[]
    for year,start,end in ((2024,"2024-01","2025-01"),(2025,"2025-01","2026-01")):
        lo,hi=(int(datetime.fromisoformat(x+"-01T00:00:00+00:00").timestamp()) for x in (start,end))
        mask=(data["t"]>=lo)&(data["t"]<hi)
        if mask.any():
            result.append((year,int(mask.sum()),int(len(np.unique(data["g"][mask]))),
                           int(len(np.unique(data["pid"][mask])))))
        else: result.append((year,0,0,0))
    return result

def write_rating_distribution(path,out_csv):
    data=readbin(path)
    edges=(0,1000,1500,1800,2000,2200,2300,2400,2500,2600,2700,2800,2900,3000,10000)
    n=len(edges)-1
    samples=np.zeros(n,dtype=np.int64); labels=np.zeros((n,3),dtype=np.int64)
    game_chunks=[[] for _ in range(n)]; player_chunks=[[] for _ in range(n)]
    for lo in range(0,len(data),50000):
        chunk=data[lo:lo+50000]
        r=chunk["r"]
        for i,(low,high) in enumerate(zip(edges,edges[1:])):
            mask=(r>=low)&(r<high)
            if not mask.any(): continue
            samples[i]+=int(mask.sum())
            labels[i]+=np.bincount(chunk["y"][mask],minlength=3)
            game_chunks[i].append(chunk["g"][mask].copy())
            player_chunks[i].append(chunk["pid"][mask].copy())
    rows=[]; total=max(1,int(samples.sum()))
    for i,(low,high) in enumerate(zip(edges,edges[1:])):
        games=np.unique(np.concatenate(game_chunks[i])) if game_chunks[i] else np.array([],dtype=np.int64)
        players=np.unique(np.concatenate(player_chunks[i])) if player_chunks[i] else np.array([],dtype=np.int64)
        n_samples=int(samples[i]); w,d,l=map(int,labels[i])
        rows.append((f"[{low},{high})",len(players),len(games),n_samples,n_samples/total,
                     w,d,l,w/max(1,n_samples),d/max(1,n_samples),l/max(1,n_samples)))
    out_csv=Path(out_csv); out_csv.parent.mkdir(parents=True,exist_ok=True)
    with out_csv.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(("elo_bin","unique_players","unique_games","samples",
            "sample_percentage","wins","draws","losses","win_rate","draw_rate","loss_rate")); writer.writerows(rows)
    return int(len(np.unique(data["g"])))

def verify_packs(cfg):
    base=absolute("datasets/blitz_wdl_v2")
    paths=[(base/"development/train/train.bin","mixed_rating_proxy_v1"),
           (base/"development/validation/valid.bin","lagged_both_v1"),
           (base/"development/validation_titled_tuesday/valid.bin","lagged_both_v1"),
           (base/"final_train/train.bin","mixed_rating_proxy_v1")]
    arrays=[]; db=sqlite3.connect(absolute(cfg.get("core_index","indexes/games.sqlite")))
    for path in paths:
        bin_path,policy=path
        pack_meta=json.loads((bin_path.parent/"pack.json").read_text())
        if pack_meta.get("rating_policy")!=policy: raise ValueError("wrong rating policy "+str(bin_path))
        if not bin_path.stat().st_size:
            if policy=="mixed_rating_proxy_v1" and "validation" not in str(bin_path):
                raise ValueError("empty training pack "+str(bin_path))
            arrays.append(None)
            continue
        data=readbin(bin_path)
        for lo in range(0,len(data),50000):
            chunk=data[lo:lo+50000]
            if not np.isfinite(chunk["x"]).all(): raise ValueError("non-finite feature "+str(bin_path))
            if not np.isin(chunk["y"],[0,1,2]).all(): raise ValueError("invalid label "+str(bin_path))
            if not np.isin(chunk["side"],[0,1]).all(): raise ValueError("invalid side "+str(bin_path))
            if not np.all(chunk["x"][:,15,2:5]==0): raise ValueError("target result mask not zero "+str(bin_path))
            if not np.all(chunk["x"][:,:15,2:5].sum(axis=2)==1):
                raise ValueError("historical W/D/L is not one-hot "+str(bin_path))
            if not np.allclose(chunk["x"][:,15,1]+chunk["x"][:,15,0]/2,chunk["r"],atol=1e-4):
                raise ValueError("target rating does not match proxy token "+str(bin_path))
            sorted_hist=np.sort(chunk["hist"],axis=1)
            if np.any(sorted_hist[:,1:]==sorted_hist[:,:-1]):
                raise ValueError("duplicate history IDs "+str(bin_path))
        for pos in np.linspace(0,len(data)-1,min(128,len(data)),dtype=np.int64):
            row=data[int(pos)]; pid,g,side=int(row["pid"]),int(row["g"]),int(row["side"])
            target=db.execute("SELECT start,finish,jw,jb,yw,base,inc FROM games WHERE g=?",(g,)).fetchone()
            pre=db.execute("SELECT me,opp,self_source_end,opp_source_g,opp_source_end FROM pre WHERE g=? AND pid=? AND policy=?",
                           (g,pid,policy)).fetchone()
            if target is None or pre is None: raise ValueError("pack row missing source "+str((g,pid)))
            if pre[2]>=target[0]: raise ValueError("self proxy is not pregame "+str((g,pid)))
            if policy=="mixed_rating_proxy_v1" and (pre[3]!=g or pre[4]!=target[1]):
                raise ValueError("mixed opponent is not current-game post rating "+str((g,pid)))
            if policy=="lagged_both_v1" and pre[4]>=target[0]:
                raise ValueError("validation opponent proxy is not pregame "+str((g,pid)))
            expected_y=target[4] if side==0 else 2-target[4]
            if int(row["y"])!=expected_y or int(row["t"])!=target[0]:
                raise ValueError("label or timestamp mismatch "+str((g,pid)))
            exp=np.asarray([pre[0]-pre[1],(pre[0]+pre[1])/2],dtype=np.float32)
            if not np.allclose(row["x"][15,:2],exp): raise ValueError("target rating feature mismatch "+str((g,pid)))
            for idx,hid in enumerate(row["hist"]):
                h=db.execute("""SELECT z.start,z.finish,z.jw,z.jb,z.yw,z.base,z.inc,o.side
                    FROM games z JOIN owners o ON o.g=z.g WHERE z.g=? AND o.pid=?""",
                    (int(hid),pid)).fetchone()
                if h is None or h[1]>=target[0] or int(hid)==g or h[7] not in (0,1):
                    raise ValueError("invalid historical source "+str((g,pid,hid)))
                hm,ho,hy=(h[2],h[3],h[4]) if h[7]==0 else (h[3],h[2],2-h[4])
                hx=row["x"][idx]
                if not np.allclose(hx[:2],[hm-ho,(hm+ho)/2]) or not np.array_equal(hx[2:5],np.eye(3,dtype=np.float32)[hy]) or not np.allclose(hx[5:7],[h[5],h[6]]):
                    raise ValueError("historical feature mismatch "+str((g,pid,hid)))
        arrays.append(data)
    db.close()
    train_games=set() if arrays[0] is None else set(map(int,np.unique(arrays[0]["g"])))
    valid_games=set() if arrays[1] is None else set(map(int,np.unique(arrays[1]["g"])))
    tt_games=set() if arrays[2] is None else set(map(int,np.unique(arrays[2]["g"])))
    if train_games & valid_games:
        raise ValueError("development train and validation target IDs overlap")
    if not tt_games.issubset(valid_games): raise ValueError("Titled Tuesday validation is not a validation subset")
    result={"status":"PASS","files":{str(p.relative_to(ROOT)):0 if d is None else len(d) for (p,_),d in zip(paths,arrays)},
            "development_train_unique_games":len(train_games),
            "validation_unique_games":len(valid_games),"titled_tuesday_validation_unique_games":len(tt_games)}
    out=absolute("reports/quality-v2.json")
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    return result

def write_stage_progress(raw_root,stage,extra=None):
    path=Path(raw_root)/"progress.json"
    if path.exists():
        data=json.loads(path.read_text())
    else:
        data={"pipeline_version":"blitz_wdl_v2"}
    data["current_stage"]=stage
    data["stage_updated_at"]=datetime.now(timezone.utc).isoformat()
    if extra: data.update(extra)
    tmp=path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data,indent=2))
    tmp.replace(path)

def run_all(cfg,shard_name):
    lock_path=absolute("runs/dataset-v2.lock")
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock=open(lock_path,"a+")
    try:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError("dataset pipeline already running; use status_dataset.sh")
    shard=selected_shard(cfg,shard_name)
    raw=absolute(shard["raw_root"])
    raw.mkdir(parents=True,exist_ok=True)
    db=absolute(cfg.get("core_index","indexes/games.sqlite"))
    pilot=absolute(cfg.get("pilot_index","indexes/pilot-500-v2.sqlite"))
    if pilot.exists():
        merge_index(pilot,db)
    print("collection shard",shard_name,"offset",shard["offset"],"limit",shard["limit"],
          "raw_root",raw,"core_index",db,flush=True)
    for stage_name,years in (("download_2025","2025"),):
        write_stage_progress(raw,stage_name)
        child=subprocess.Popen(collector_command(cfg,shard,years),cwd=ROOT)
        while child.poll() is None: time.sleep(10)
        rc=child.wait()
        if rc:
            write_stage_progress(raw,"collection_paused",{"last_error":f"{stage_name} exit status {rc}"})
            print(stage_name,"paused",rc,"; manifests are resumable",flush=True)
            return rc
    if any(raw.glob("*/index.json")):
        write_stage_progress(raw,"indexing_compact_archives")
        index(raw,db,append=db.exists(),complete_only=False,finalize=True,
              cohort=absolute(cfg["cohort_file"]))
    while not pilot.exists():
        write_stage_progress(raw,"awaiting_pilot_index",
            {"last_error":"waiting for verified pilot index transfer; core archive collection is complete"})
        print("waiting for pilot index at",pilot,"; collection manifests are preserved",flush=True)
        time.sleep(60)
    merge_index(pilot,db)
    write_stage_progress(raw,"rating_history")
    build_history(db)
    write_stage_progress(raw,"sizing_usable_targets")
    build_proxy(db,"mixed_rating_proxy_v1",cfg["final_train_start"],cfg["final_train_end_exclusive"])
    ensure_target_scale(cfg,db,raw)
    events_path=absolute("raw/validation_tt/events_2025.csv")
    opponent_roster=absolute("raw/validation_tt/opponents.csv")
    build_titled_tuesday_events(db,events_path,opponent_roster)
    write_stage_progress(raw,"targeted_validation_opponent_history")
    supplement=absolute("raw/validation_tt/opponents")
    subprocess.run([sys.executable,"-u","-m","data_processing.tt_supplement",str(db),
                    str(events_path),str(supplement),"--max-archive-months",
                    str(cfg.get("validation_history_max_archive_months",12)),
                    "--min-archive-month",cfg.get("validation_history_min_archive_month","2025-01")],
                    cwd=ROOT,check=False)
    write_stage_progress(raw,"rating_proxies")
    build_proxy(db,"lagged_both_v1",cfg["train_start"],cfg["train_end_exclusive"])
    build_proxy(db,"lagged_both_v1",cfg["validation_start"],cfg["validation_end_exclusive"])
    audit_proxy_error(db,cfg["train_start"],cfg["train_end_exclusive"],absolute("reports/ratings"))
    write_stage_progress(raw,"packing")
    build_dataset_packs(cfg)
    verify_packs(cfg)
    write_stage_progress(raw,"test_2026_titled_tuesday")
    subprocess.run([sys.executable,"-u","-m","data_processing.test_2026_tt",
                    "--config","configs/test_2026_tt.json"],cwd=ROOT,check=True)
    write_stage_progress(raw,"reporting")
    report_dataset(cfg)
    write_stage_progress(raw,"complete")
    return 0

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("collect","resume","status","validate","index",
        "build-windows","pack","report","verify","merge-index","all"))
    p.add_argument("--config",type=Path,default=Path("configs/dataset_v2.json"))
    p.add_argument("--shard",default="remaining_4358_remote")
    p.add_argument("--raw-root",type=Path)
    p.add_argument("--db",type=Path)
    p.add_argument("--source-db",type=Path)
    p.add_argument("--append",action="store_true")
    p.add_argument("--finalize",action="store_true")
    a=p.parse_args()
    cfg=load_config(a.config)
    shard=selected_shard(cfg,a.shard)
    raw=absolute(a.raw_root or shard["raw_root"])
    db=absolute(a.db or cfg.get("core_index","indexes/games.sqlite"))
    if a.command in ("collect","resume"):
        return subprocess.run(collector_command(cfg,shard),cwd=ROOT).returncode
    if a.command=="status":
        progress=raw/"progress.json"
        if progress.exists(): print(progress.read_text())
        else: print(json.dumps(manifest_counts(raw),indent=2))
        if db.exists():
            c=sqlite3.connect(db)
            print("core index",{t:c.execute("SELECT count(*) FROM "+t).fetchone()[0]
                                for t in ("players","games","owners","gaps")})
            c.close()
        return 0
    if a.command=="validate":
        validate_manifests(raw,allow_incomplete=True); return 0
    if a.command=="index":
        index(raw,db,append=a.append,complete_only=True,finalize=a.finalize or not a.append,
              cohort=absolute(cfg["cohort_file"])); return 0
    if a.command=="build-windows":
        build_proxy_data(cfg,db); return 0
    if a.command=="pack":
        build_dataset_packs(cfg); return 0
    if a.command=="report":
        report_dataset(cfg); return 0
    if a.command=="verify":
        verify_packs(cfg); return 0
    if a.command=="merge-index":
        if not a.source_db: raise ValueError("--source-db is required")
        merge_index(absolute(a.source_db),db); return 0
    if a.command=="all":
        return run_all(cfg,a.shard)
    return 2

if __name__=="__main__":
    raise SystemExit(main())
