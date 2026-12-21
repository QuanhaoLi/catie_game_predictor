"""Resumable, isolated 2026 Titled Tuesday dataset builder."""
import argparse
import fcntl
import json
import os
import sqlite3
import subprocess
import sys
import time
from datetime import datetime,timezone
from pathlib import Path

from data_processing.index_games import index
from data_processing.development.pipeline import merge_index
from data_processing.rating_history import build_history,build_proxy
from data_processing.titled_tuesday.tt2026_events import collect_catalog,load_catalog
from data_processing.titled_tuesday.tt2026_history import (
    collect_planned_months,plan_backfill_queue,plan_initial_queue,
    reconcile_queue,resolve_player_identities)
from data_processing.titled_tuesday.tt2026_pack import build_outputs,build_target_master,verify_dataset

UTC=timezone.utc
ROOT=Path(__file__).resolve().parents[2]

def absolute(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def load_config(path):
    cfg=json.loads(absolute(path).read_text())
    if cfg.get("dataset_version")!="tt2026_v1": raise ValueError("unsupported TT dataset version")
    if cfg.get("download_new_2024_history",False): raise ValueError("new 2024 history downloads are prohibited")
    if cfg.get("rating_policy")!="lagged_both_v1": raise ValueError("TT test requires lagged_both_v1")
    return cfg

def write_progress(cfg,stage,extra=None):
    path=absolute("reports/tt2026/progress.json"); path.parent.mkdir(parents=True,exist_ok=True)
    state=json.loads(path.read_text()) if path.exists() else {
        "pipeline_version":"tt2026_v1","started_at":datetime.now(UTC).isoformat()}
    state["current_stage"]=stage; state["updated_at"]=datetime.now(UTC).isoformat()
    if extra: state.update(extra)
    temp=path.with_suffix(".json.tmp"); temp.write_text(json.dumps(state,indent=2,default=str)+"\n"); temp.replace(path)
    return state

def _has_indexed_main(db_path):
    db_path=Path(db_path)
    if not db_path.is_file(): return False
    db=sqlite3.connect(db_path.resolve().as_uri()+"?mode=ro",uri=True)
    try:
        tables={row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type=?",("table",))}
        if not {"games","players","owners"}.issubset(tables): return False
        return bool(db.execute("SELECT 1 FROM games LIMIT 1").fetchone()
                    and db.execute("SELECT 1 FROM players LIMIT 1").fetchone())
    finally: db.close()

def _existing_event_identities(db_path,expected_events,expected_rounds):
    if not _has_indexed_main(db_path): return None
    db=sqlite3.connect(Path(db_path).resolve().as_uri()+"?mode=ro",uri=True)
    try:
        tables={row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type=?",("table",))}
        needed={"tt_events","tt_rounds","tt_groups","tt_games","tt_player_identities"}
        if not needed.issubset(tables): return None
        event_count=db.execute("SELECT count(*) FROM tt_events").fetchone()[0]
        round_count=db.execute("SELECT count(*) FROM tt_rounds").fetchone()[0]
        group_count=db.execute("SELECT count(*) FROM tt_groups").fetchone()[0]
        game_count=db.execute("SELECT count(*) FROM tt_games").fetchone()[0]
        if event_count!=expected_events or round_count!=expected_events*expected_rounds:
            return None
        if group_count<round_count or not game_count: return None
        names=set()
        for white,black in db.execute("""SELECT t.white_username,t.black_username FROM tt_games t
            JOIN tt_events e ON e.event_id=t.event_id WHERE e.split!='excluded'"""):
            names.update(str(name).strip().lower() for name in (white,black) if name)
        identities=db.execute("SELECT username,status FROM tt_player_identities").fetchall()
        identity_map={str(name).lower():status for name,status in identities}
        if len(identity_map)!=len(names) or not names.issubset(identity_map): return None
        if any(identity_map[name] not in ("resolved","permanent") for name in names): return None
        return {"completed_events":event_count,"completed_rounds":round_count,
                "completed_groups":group_count,"completed_games":game_count,
                "participants":len(names),"resolved":len(names),
                "failed":sum(identity_map[name]=="permanent" for name in names),
                "reused_existing_metadata":True}
    finally: db.close()

def _completed_archive_collection(raw_root):
    result={}
    for scope in ("core","external"):
        root=Path(raw_root)/scope
        path=root/"progress.json"
        try: state=json.loads(path.read_text())
        except (OSError,ValueError): return None
        selected=int(state.get("selected_shard_accounts",-1))
        completed=int(state.get("completed_accounts",-1))
        pending=int(state.get("pending_accounts",-1))
        expected=int(state.get("expected_archive_months",-1))
        downloaded=int(state.get("downloaded_archive_months",-1))
        failed=int(state.get("failed_archive_months",0))
        manifests=len(list(root.glob("*/index.json")))
        if (selected<0 or completed!=selected or pending!=0 or state.get("failed_accounts",0)
            or downloaded+failed!=expected or manifests!=selected):
            return None
        result[scope]={"status":"complete","resumed_from_compact_manifests":True,
            "players":selected,"downloaded_archive_months":downloaded,
            "failed_archive_months":failed,"successful_requests":state.get("successful_requests")}
    return result

def progress_callback(cfg):
    def update(data):
        write_progress(cfg,data.get("current_stage","collect_events"),data)
    return update

def history_progress_callback(cfg):
    def update(scope,data):
        write_progress(cfg,"collect_history_"+scope,{"scope":scope,"collector_progress":data})
    return update

def index_test_history(cfg):
    raw=absolute(cfg["raw_root"]); db=absolute(cfg["test_index"])
    main=absolute(cfg["main_index"])
    if not _has_indexed_main(db): merge_index(main,db)
    for scope in ("core","external"):
        root=raw/scope; roster=raw/f"queue_{scope}.csv"
        if roster.exists() and any(root.glob("*/index.json")):
            index(root,db,append=True,complete_only=False,finalize=False,
                cohort=roster,is_core_player=(scope=="core"))
    build_history(db)

def collect_queue(cfg):
    result=collect_planned_months(absolute(cfg["test_index"]),absolute(cfg["raw_root"]),
        progress_callback=history_progress_callback(cfg),
        progress_interval_seconds=int(cfg.get("progress_interval_seconds",60)),
        processing_workers=int(cfg.get("processing_workers",4)),
        max_pending_compactions=int(cfg.get("max_pending_compactions",8)))
    paused=[(scope,item.get("return_code")) for scope,item in result.items()
        if item.get("status")=="paused"]
    if paused:
        write_progress(cfg,"collection_paused",{"paused_scopes":paused})
        raise RuntimeError("TT archive collection paused; cached months are resumable")
    return result

def build_windows(cfg):
    db=absolute(cfg["test_index"]); out=absolute(cfg["output_root"])
    targets,labels,event_file=build_target_master(db,absolute(cfg["event_catalog"]),out)
    build_history(db)
    build_proxy(db,cfg["rating_policy"],"2026-01-01T00:00:00Z","2027-01-01T00:00:00Z",
        events=str(event_file))
    return targets,labels,event_file

def training_job_active():
    pid_file=absolute("logs/dataset-v2.pid")
    if not pid_file.exists(): return False
    try: pid=int(pid_file.read_text().strip())
    except (ValueError,OSError): return False
    try: os.kill(pid,0)
    except ProcessLookupError: return False
    except PermissionError: return True
    cmd=Path(f"/proc/{pid}/cmdline")
    try:
        command=cmd.read_bytes()
        return (b"data_processing.development.pipeline" in command
                or b"data_processing.development.pipeline" in command)
    except OSError: return False

def training_set_ready(cfg):
    summary_path=absolute("reports/dataset-v2-summary.json")
    quality_path=absolute("reports/quality-v2.json")
    if not summary_path.is_file() or not quality_path.is_file(): return False
    try:
        summary=json.loads(summary_path.read_text()); quality=json.loads(quality_path.read_text())
    except (OSError,ValueError): return False
    return bool(summary.get("counts",{}).get("target_goal_met")) and quality.get("status")=="PASS"

def run_all(cfg,run_enabled=False,config_path=None):
    if not run_enabled:
        print("TT dataset build is gated. Re-run with --run after the training-set job is stopped.",flush=True)
        return 2
    if training_job_active():
        raise RuntimeError("training-set pipeline is still active; wait for it to finish and stop before TT collection")
    if not training_set_ready(cfg):
        raise RuntimeError("verified training-set summary is missing or target goal is not met; refusing TT collection")
    lock_path=absolute("runs/tt2026.lock"); lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock=open(lock_path,"a+")
    try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError: raise RuntimeError("TT dataset pipeline already running; use status")
    cfg_path=absolute(config_path or "configs/data/tt2026.json")
    raw=absolute(cfg["raw_root"]); db=absolute(cfg["test_index"])
    raw.mkdir(parents=True,exist_ok=True)
    seen_ids=cfg.get("seen_event_ids",())
    review_ids=cfg.get("review_event_ids",())
    excluded_ids=cfg.get("excluded_event_ids",())
    events=load_catalog(absolute(cfg["event_catalog"]),seen_ids,review_ids,excluded_ids)
    event_progress=_existing_event_identities(db,len(events),cfg["expected_rounds_per_event"])
    if event_progress is not None:
        # This path resumes after archive download from the complete sanitized
        # index; it avoids repeating cached profile, round, group, and identity work.
        write_progress(cfg,"resume_existing_event_metadata",event_progress)
    else:
        write_progress(cfg,"discover_events",{"total_events":len(events)})
        event_progress=collect_catalog(absolute(cfg["event_catalog"]),raw,db,
            cutoff_date=cfg["cutoff_date_utc"],expected_rounds=cfg["expected_rounds_per_event"],
            progress_callback=progress_callback(cfg),seen_event_ids=seen_ids,
            review_event_ids=review_ids,excluded_event_ids=excluded_ids)
        write_progress(cfg,"merge_existing_history",{"event_progress":event_progress})
        if not _has_indexed_main(db): merge_index(absolute(cfg["main_index"]),db)
        write_progress(cfg,"resolve_player_ids",{"total_players":len(event_progress)})
        identities=resolve_player_identities(db,absolute(cfg["main_index"]),raw,
            progress_callback=lambda data:write_progress(cfg,"resolve_player_ids",data))
        event_progress={**event_progress,"identity_resolution":identities}
        write_progress(cfg,"plan_history",event_progress)
    queue=plan_initial_queue(db,absolute(cfg["main_index"]),db,cfg["history_lower_bound"])
    collection=_completed_archive_collection(raw)
    if collection is None:
        collection=collect_queue(cfg)
    else:
        write_progress(cfg,"resume_completed_archive_collection",{"collection":collection})
    reconciled=reconcile_queue(db,raw)
    write_progress(cfg,"index_target_months",{"initial_queue":queue,"collection":collection,
        "queue_status_counts":reconciled})
    index_test_history(cfg)
    backfill_rounds=0
    for backfill_rounds in range(1,25):
        planned=plan_backfill_queue(db,db,raw,cfg["history_lower_bound"])
        write_progress(cfg,"plan_history_backfill",{"backfill_round":backfill_rounds,**planned})
        if not planned["backfill_months_added"]: break
        collection=collect_queue(cfg)
        reconciled=reconcile_queue(db,raw)
        write_progress(cfg,"index_history_backfill",{"backfill_round":backfill_rounds,
            "collection":collection,"queue_status_counts":reconciled})
        index_test_history(cfg)
    write_progress(cfg,"build_target_master")
    targets,labels,event_file=build_windows(cfg)
    write_progress(cfg,"pack_feature_only_samples",{"target_games":len(targets),"label_rows":len(labels)})
    result=build_outputs(db,event_file,absolute(cfg["output_root"]),targets,labels,cfg_path)
    write_progress(cfg,"verify_frozen_dataset",result)
    quality=verify_dataset(absolute(cfg["output_root"]))
    report={"dataset_version":cfg["dataset_version"],"event_count":len(events),
        "identities":identities,"initial_queue":queue,"backfill_rounds":backfill_rounds,
        "test_summary":result,"quality":quality,"built_at":datetime.now(UTC).isoformat()}
    report_path=absolute("reports/tt2026/final-summary.json")
    report_path.parent.mkdir(parents=True,exist_ok=True)
    report_path.write_text(json.dumps(report,indent=2,default=str)+"\n")
    write_progress(cfg,"complete",report)
    print(json.dumps(report,indent=2),flush=True)
    return 0

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("discover","collect-events","resolve-players",
        "plan-history","collect-history","index-history","plan-backfill","build-windows",
        "pack","verify","report","status","resume","all"))
    parser.add_argument("--config",type=Path,default=Path("configs/data/tt2026.json"))
    parser.add_argument("--run",action="store_true",help="explicitly allow API/data-building work")
    args=parser.parse_args(); cfg=load_config(args.config)
    if args.command=="status":
        path=absolute("reports/tt2026/progress.json")
        print(path.read_text() if path.exists() else json.dumps({"status":"not_started"}))
        return 0
    if args.command=="discover":
        events=load_catalog(absolute(cfg["event_catalog"]),cfg.get("seen_event_ids",()),
            cfg.get("review_event_ids",()),cfg.get("excluded_event_ids",()))
        print(json.dumps({"dataset_version":cfg["dataset_version"],"events":len(events),
            "statuses":{s:sum(e["split"]==s for e in events.values()) for s in ("test","seen","review","excluded")}},indent=2))
        return 0
    if args.command=="verify": print(verify_dataset(absolute(cfg["output_root"]))); return 0
    if args.command=="report":
        path=absolute(cfg["output_root"])/"reports"/"summary.json"
        print(path.read_text()); return 0
    if not args.run:
        raise SystemExit("Read-only by default. Add --run only after the training-set job is stopped.")
    if args.command in ("all","resume"):
        return run_all(cfg,run_enabled=True,config_path=args.config)
    if args.command=="collect-events":
        return 0 if collect_catalog(absolute(cfg["event_catalog"]),absolute(cfg["raw_root"]),
            absolute(cfg["test_index"]),cutoff_date=cfg["cutoff_date_utc"],
            expected_rounds=cfg["expected_rounds_per_event"],
            seen_event_ids=cfg.get("seen_event_ids",()),review_event_ids=cfg.get("review_event_ids",()),
            excluded_event_ids=cfg.get("excluded_event_ids",()))["completed_events"] else 1
    db=absolute(cfg["test_index"]); raw=absolute(cfg["raw_root"])
    if args.command=="resolve-players":
        print(resolve_player_identities(db,absolute(cfg["main_index"]),raw)); return 0
    if args.command=="plan-history":
        print(plan_initial_queue(db,absolute(cfg["main_index"]),db,cfg["history_lower_bound"])); return 0
    if args.command=="collect-history":
        print(collect_queue(cfg))
        print(reconcile_queue(db,raw)); return 0
    if args.command=="index-history": index_test_history(cfg); return 0
    if args.command=="plan-backfill":
        print(plan_backfill_queue(db,db,raw,cfg["history_lower_bound"])); return 0
    if args.command in ("build-windows","pack"):
        targets,labels,event_file=build_windows(cfg)
        print(build_outputs(db,event_file,absolute(cfg["output_root"]),targets,labels,absolute(args.config)))
        return 0
    return 2

if __name__=="__main__": raise SystemExit(main())
