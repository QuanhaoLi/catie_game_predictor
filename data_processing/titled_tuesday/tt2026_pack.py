"""Build feature-only 2026 TT samples, separate labels, and coverage manifests."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import subprocess
import tempfile
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.pack import ROW,pack,readbin
from data_processing.rating_history import build_history,build_proxy

UTC=timezone.utc
ROOT=Path(__file__).resolve().parents[2]

def absolute(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()

def _event_id_from_url(value):
    match=re.search(r"-(\d+)$",Path(str(value or "")).name)
    return int(match.group(1)) if match else None

def build_target_master(db_path,events_path,output_root):
    db=sqlite3.connect(db_path)
    name_map=_player_name_map(db)
    catalog={}
    with open(events_path,encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f): catalog[int(row["event_id"])]=row
    targets=[]; labels=[]; event_rows=[]
    sql="""SELECT t.game_id,t.event_id,t.round_number,t.group_number,t.game_url,
      t.white_username,t.black_username,t.time_control,t.time_class,t.rules,t.tournament_url,
      t.start_time,t.end_time,e.event_date,e.split,e.validation_status,
      g.start,g.finish,g.base,g.inc,g.yw,g.jw,g.jb,g.rated,g.tour,g.bad,g.conflict
      FROM tt_games t JOIN tt_events e ON e.event_id=t.event_id
      LEFT JOIN games g ON g.g=t.game_id ORDER BY e.event_date,t.round_number,t.group_number,t.game_id"""
    for row in db.execute(sql):
        (gid,eid,round_no,group_no,game_url,white,black,api_tc,api_class,api_rules,api_tour,
         api_start,api_end,event_date,split,event_validation,start,finish,base,inc,yw,jw,jb,rated,tour,bad,conflict)=row
        status="candidate"
        reason=[]
        if split=="excluded": status="excluded_event"
        elif start is None: status="missing_archive_target"; reason.append("game_id_absent_from_player_archives")
        else:
            if bad: status="invalid_target"; reason.append("parse_"+str(bad))
            if conflict: status="invalid_target"; reason.append("metadata_conflict")
            if yw not in (0,1,2): status="invalid_target"; reason.append("invalid_result")
            if not (start>0 and finish>start): status="invalid_target"; reason.append("invalid_time")
            archive_eid=_event_id_from_url(tour)
            if archive_eid is not None and archive_eid!=int(eid):
                status="review_event_mismatch"; reason.append("archive_tournament_id_mismatch")
            if datetime.fromtimestamp(int(start),UTC).date().isoformat()!=event_date:
                status="review_date_mismatch"; reason.append("event_date_differs_from_game_start_date")
        event=catalog.get(int(eid),{})
        if event.get("split")=="excluded": status="excluded_event"
        effective_split=event.get("split",split)
        if status.startswith("review_") and effective_split in ("test","seen"):
            effective_split="review"
        targets.append({"game_id":int(gid),"event_id":int(eid),"event_date":event_date,
            "round_number":int(round_no or 0),"group_number":int(group_no or 0),
            "split":effective_split,"status":status,"reason":";".join(reason) or None,
            "game_url":game_url,"white_username":white,"black_username":black,
            "white_player_id":name_map.get(str(white or "").lower()),
            "black_player_id":name_map.get(str(black or "").lower()),
            "start_time_utc":start,"end_time_utc":finish,"base_seconds":base,"increment_seconds":inc,
            "rules":"chess" if start is not None else api_rules,"time_class":"blitz" if start is not None else api_class,
            "rated":rated,"tournament_url":tour or api_tour,"api_event_validation":event_validation})
        labels.append({"game_id":int(gid),"event_id":int(eid),"split":effective_split,
            "white_result":yw if start is not None else None,
            "black_result":(2-yw if yw in (0,2) else 1) if start is not None and yw in (0,1,2) else None,
            "white_rating_post":jw,"black_rating_post":jb,"rated":rated,
            "label_validation_status":"ready" if status=="candidate" else status})
        if status in ("candidate","review_event_mismatch","review_date_mismatch") and effective_split in ("test","seen","review"):
            event_rows.append((int(gid),int(eid),effective_split))
    db.close()
    out=Path(output_root); (out/"metadata").mkdir(parents=True,exist_ok=True)
    (out/"labels").mkdir(parents=True,exist_ok=True); (out/"samples").mkdir(parents=True,exist_ok=True)
    event_file=out/"metadata"/"target_events.csv"
    with event_file.open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f); writer.writerow(("g","eid","split")); writer.writerows(event_rows)
    target_columns=("game_id","event_id","event_date","round_number","group_number","split",
        "status","reason","game_url","white_username","black_username","start_time_utc",
        "white_player_id","black_player_id","end_time_utc","base_seconds","increment_seconds","rules","time_class","rated",
        "tournament_url","api_event_validation")
    label_columns=("game_id","event_id","split","white_result","black_result",
        "white_rating_post","black_rating_post","rated","label_validation_status")
    pd.DataFrame(targets,columns=target_columns).to_parquet(out/"metadata"/"games.parquet",index=False)
    pd.DataFrame(labels,columns=label_columns).to_parquet(out/"labels"/"targets.parquet",index=False)
    return targets,labels,event_file

def _player_name_map(db):
    mapping={}
    for pid,username,alias,original,canonical in db.execute("""SELECT pid,username,alias,
      original_username,canonical_username FROM players"""):
        for name in (username,alias,original,canonical):
            key=str(name or "").strip().lower()
            if key and key not in mapping: mapping[key]=int(pid)
            elif key and mapping.get(key)!=int(pid): mapping[key]=None
    return mapping

def _split_pack(db_path,event_file,output_root):
    db=sqlite3.connect(db_path); name_map=_player_name_map(db)
    final=Path(output_root); samples=final/"samples"; labels_root=final/"labels"
    sample_rows=[]; label_rows=[]; split_counts={}; split_positions={name:0 for name in ("test","seen","review")}
    with tempfile.TemporaryDirectory(prefix="tt2026-packed-") as tmp:
        packed=Path(tmp)/"packed"
        pack(argparse.Namespace(db=str(db_path),out=packed,pre=None,events=str(event_file),blocked=None,
            rating_policy="lagged_both_v1",target_split="validation"))
        for split in ("test","seen","review"):
            src=packed/(split+".bin"); count=src.stat().st_size//ROW.itemsize
            split_counts[split]={"views":count,"unique_games":0}
            feature_path=samples/(split+".bin")
            with feature_path.open("wb") as feature_out:
                if count:
                    data=readbin(src)
                    for row in data:
                        gid,pid,side,y,r,t,eid,hist=row["g"],row["pid"],row["side"],row["y"],row["r"],row["t"],row["eid"],row["hist"]
                        target=db.execute("SELECT start,finish,base,inc,yw,wn,bn FROM games WHERE g=?",(int(gid),)).fetchone()
                        pre=db.execute("""SELECT me,opp,self_source_g,self_source_end,opp_source_g,opp_source_end
                          FROM pre WHERE g=? AND pid=? AND policy='lagged_both_v1'""",(int(gid),int(pid))).fetchone()
                        if target is None or pre is None: raise ValueError(("missing test audit row",int(gid),int(pid)))
                        target_start,target_end,base,inc,yw,wn,bn=target
                        opponent_name=bn if int(side)==0 else wn
                        opponent_id=name_map.get(str(opponent_name or "").lower())
                        event=db.execute("SELECT event_id,round_number,group_number,event_date FROM tt_games t JOIN tt_events e USING(event_id) WHERE game_id=?",(int(gid),)).fetchone()
                        if event is None: raise ValueError(("missing TT target event",int(gid)))
                        event_id,round_no,group_no,event_date=event
                        history_ids=list(map(int,hist))
                        end_map={int(g):int(end) for g,end in db.execute(
                            "SELECT g,finish FROM games WHERE g IN ("+",".join("?" for _ in history_ids)+")",history_ids)} if history_ids else {}
                        source_self_end=int(pre[3]); source_opp_end=int(pre[5])
                        sample_id=hashlib.sha256(f"tt2026_v1|{int(gid)}|{int(pid)}".encode()).hexdigest()[:24]
                        sample_rows.append({"sample_id":sample_id,"event_id":int(event_id),
                            "view_index":split_positions[split],
                            "event_date":event_date,"round_number":int(round_no or 0),"group_number":int(group_no or 0),
                            "game_id":int(gid),"target_player_id":int(pid),
                            "target_opponent_id":int(opponent_id) if opponent_id is not None else None,
                            "perspective":"white" if int(side)==0 else "black",
                            "target_start_time":int(target_start),"player_rating_pre_proxy":int(pre[0]),
                            "opponent_rating_pre_proxy":int(pre[1]),
                            "player_rating_source_game_id":int(pre[2]),
                            "opponent_rating_source_game_id":int(pre[4]),
                            "player_rating_source_end_time":source_self_end,
                            "opponent_rating_source_end_time":source_opp_end,
                            "player_rating_age_seconds":int(target_start)-source_self_end,
                            "opponent_rating_age_seconds":int(target_start)-source_opp_end,
                            "history_game_ids":history_ids,
                            "history_end_times":[end_map[x] for x in history_ids],
                            "rating_policy":"lagged_both_v1","split":split,"data_version":"tt2026_v1"})
                        split_positions[split]+=1
                        label_rows.append({"sample_id":sample_id,"game_id":int(gid),
                            "target_player_id":int(pid),"perspective":"white" if int(side)==0 else "black",
                            "label_wdl":int(y)})
                        feature_out.write(row["x"].astype("<f4",copy=False).tobytes())
            if count:
                split_counts[split]["unique_games"]=len({x["game_id"] for x in sample_rows if x["split"]==split})
    db.close()
    sample_columns=("sample_id","view_index","event_id","event_date","round_number","group_number","game_id",
        "target_player_id","target_opponent_id","perspective","target_start_time",
        "player_rating_pre_proxy","opponent_rating_pre_proxy","player_rating_source_game_id",
        "opponent_rating_source_game_id","player_rating_source_end_time","opponent_rating_source_end_time",
        "player_rating_age_seconds","opponent_rating_age_seconds","history_game_ids","history_end_times",
        "rating_policy","split","data_version")
    label_columns=("sample_id","game_id","target_player_id","perspective","label_wdl")
    pd.DataFrame(sample_rows,columns=sample_columns).to_parquet(final/"metadata"/"sample_index.parquet",index=False)
    pd.DataFrame(label_rows,columns=label_columns).to_parquet(labels_root/"sample_labels.parquet",index=False)
    return split_counts,sample_rows

def _coverage(targets,samples,output_root):
    out=Path(output_root); sample_count={}
    for row in samples: sample_count[row["game_id"]]=sample_count.get(row["game_id"],0)+1
    rows=[]
    for target in targets:
        if target["split"] not in ("test","seen","review"): continue
        count=sample_count.get(target["game_id"],0)
        rows.append({"event_id":target["event_id"],"event_date":target["event_date"],
            "round_number":target["round_number"],"split":target["split"],"game_id":target["game_id"],
            "target_status":target["status"],"views":count,
            "coverage":"double_view" if count==2 else "single_view" if count==1 else "zero_view"})
    frame=pd.DataFrame(rows,columns=("event_id","event_date","round_number","split","game_id",
        "target_status","views","coverage"))
    if len(frame):
        by_event=frame.groupby(["event_id","event_date","split"],dropna=False).agg(
            target_games=("game_id","nunique"),double_view_games=("coverage",lambda x:int((x=="double_view").sum())),
            single_view_games=("coverage",lambda x:int((x=="single_view").sum())),
            zero_view_games=("coverage",lambda x:int((x=="zero_view").sum())),
            usable_views=("views","sum")).reset_index()
        by_event["game_coverage_rate"]=(by_event["double_view_games"]+by_event["single_view_games"])/by_event["target_games"].clip(lower=1)
        by_event["dual_view_coverage_rate"]=by_event["double_view_games"]/by_event["target_games"].clip(lower=1)
        by_event.to_csv(out/"reports"/"event_summary.csv",index=False)
        frame.groupby(["split","event_date"],dropna=False).agg(target_games=("game_id","nunique"),
            usable_views=("views","sum")).reset_index().to_csv(out/"reports"/"monthly_coverage.csv",index=False)
        frame.groupby(["split","round_number"],dropna=False).agg(target_games=("game_id","nunique"),
            usable_views=("views","sum")).reset_index().to_csv(out/"reports"/"round_coverage.csv",index=False)
    frame.to_csv(out/"reports"/"coverage.csv",index=False)
    return frame

def _export_table(db_path,table,out):
    db=sqlite3.connect(db_path)
    try: frame=pd.read_sql_query("SELECT * FROM "+table,db)
    except Exception:
        db.close(); return False
    db.close(); frame.to_parquet(out,index=False); return True

def build_outputs(db_path,event_file,output_root,targets,labels,config_path=None):
    """Pack masked X arrays and separate target labels/metadata."""
    out=Path(output_root); (out/"metadata").mkdir(parents=True,exist_ok=True)
    (out/"labels").mkdir(parents=True,exist_ok=True); (out/"samples").mkdir(parents=True,exist_ok=True)
    reports=out/"reports"; reports.mkdir(parents=True,exist_ok=True)
    split_counts,samples=_split_pack(db_path,event_file,out)
    coverage=_coverage(targets,samples,out)
    event_path=reports/"event_summary.csv"
    if event_path.exists():
        db=sqlite3.connect(db_path)
        event_meta=pd.read_sql_query("""SELECT e.event_id,e.split,e.registered_players,e.total_rounds,
          e.rounds_seen,e.groups_seen,e.raw_game_count,e.unique_game_count,e.duplicate_game_count,
          e.validation_status,count(DISTINCT CASE WHEN p.source='game' THEN p.username END) AS actual_players
          FROM tt_events e LEFT JOIN tt_players p ON p.event_id=e.event_id GROUP BY e.event_id""",db)
        db.close()
        event_summary=pd.read_csv(event_path)
        event_meta=event_meta.rename(columns={"split":"catalog_split"})
        event_summary=event_meta.merge(event_summary,on="event_id",how="left")
        event_summary.to_csv(event_path,index=False)
    db=sqlite3.connect(db_path)
    for table,rel in (("tt_events","events.parquet"),("tt_rounds","rounds.parquet"),
                      ("tt_groups","groups.parquet"),("tt_players","players.parquet"),
                      ("archive_manifest","player_archive_manifest.parquet")):
        _export_table(db_path,table,out/"metadata"/rel)
    db.close()
    source_manifest={"dataset_version":"tt2026_v1","event_target_file":str(Path(event_file)),
        "event_target_file_sha256":sha256(event_file),"test_index":str(db_path),
        "test_index_bytes":Path(db_path).stat().st_size,"test_index_sha256":sha256(db_path),
        "config_sha256":sha256(config_path) if config_path else None,
        "source_policy":"official tournament/round/group APIs plus compact player monthly archives",
        "created_at":datetime.now(UTC).isoformat()}
    (out/"metadata"/"source_manifest.json").write_text(json.dumps(source_manifest,indent=2)+"\n")
    sample_frame=pd.DataFrame(samples)
    for split in ("test","seen","review"):
        subset_root=out/"subsets"/split; subset_root.mkdir(parents=True,exist_ok=True)
        sf=sample_frame[sample_frame.split==split] if len(sample_frame) else pd.DataFrame(columns=(
            "split","game_id","view_index","event_id","event_date","round_number"))
        game_counts=sf.groupby("game_id").size() if len(sf) else pd.Series(dtype="int64")
        dual_ids=set(map(int,game_counts[game_counts==2].index))
        single_ids=set(map(int,game_counts[game_counts==1].index))
        np.save(subset_root/"dual_view_indices.npy",
            sf[sf.game_id.isin(dual_ids)].view_index.to_numpy(dtype="i8"),allow_pickle=False)
        np.save(subset_root/"single_view_indices.npy",
            sf[sf.game_id.isin(single_ids)].view_index.to_numpy(dtype="i8"),allow_pickle=False)
        zero_ids=coverage[(coverage.split==split)&(coverage.views==0)].game_id
        np.save(subset_root/"zero_view_game_ids.npy",zero_ids.to_numpy(dtype="i8"),allow_pickle=False)
        if len(sf):
            for kind,column,format_value in (("event","event_id",str),
                                              ("month","event_date",lambda x:str(x)[:7]),
                                              ("round","round_number",str)):
                values=sf[column].map(format_value)
                for value in sorted(values.unique()):
                    np.save(subset_root/f"{kind}_{value}.npy",
                        sf.loc[values==value,"view_index"].to_numpy(dtype="i8"),allow_pickle=False)
    if len(sample_frame):
        rating_bins=[0,2000,2200,2300,2400,2500,2600,2700,2800,2900,3000,3100,3200,10000]
        sample_frame["rating_bin"]=pd.cut(sample_frame["player_rating_pre_proxy"],
            bins=rating_bins,right=False,include_lowest=True).astype(str)
        sample_frame["player_rating_age_bin"]=pd.cut(sample_frame["player_rating_age_seconds"],
            bins=[-1,600,1800,3600,21600,86400,259200,604800,2592000,float("inf")],right=False,
            labels=["10m以内","10–30m","30–60m","1–6h","6–24h","1–3d","3–7d","7–30d","30d以上"]).astype(str)
        sample_frame.groupby(["split","rating_bin"],dropna=False).agg(
            players=("target_player_id","nunique"),views=("sample_id","count")).reset_index().to_csv(
                reports/"rating_coverage.csv",index=False)
        sample_frame.groupby(["split","player_rating_age_bin"],dropna=False).agg(
            views=("sample_id","count")).reset_index().to_csv(reports/"rating_quality.csv",index=False)
    else:
        pd.DataFrame(columns=("split","rating_bin","players","views")).to_csv(reports/"rating_coverage.csv",index=False)
        pd.DataFrame(columns=("split","player_rating_age_bin","views")).to_csv(reports/"rating_quality.csv",index=False)
    target_frame=pd.DataFrame(targets)
    if len(target_frame):
        target_frame.groupby(["split","status"],dropna=False).size().rename("target_games").reset_index().to_csv(
            reports/"rejection_reasons.csv",index=False)
    summary={"dataset_version":"tt2026_v1","rating_policy":"lagged_both_v1",
        "target_games_total":len(targets),"event_statuses":target_frame["split"].value_counts().to_dict() if len(target_frame) else {},
        "target_status_counts":target_frame["status"].value_counts().to_dict() if len(target_frame) else {},
        "splits":split_counts,"coverage":{"double_view_games":int((coverage.coverage=="double_view").sum()) if len(coverage) else 0,
            "single_view_games":int((coverage.coverage=="single_view").sum()) if len(coverage) else 0,
            "zero_view_games":int((coverage.coverage=="zero_view").sum()) if len(coverage) else 0,
            "usable_views":len(samples),
            "unique_players":len({row["target_player_id"] for row in samples})},
        "built_at":datetime.now(UTC).isoformat()}
    (reports/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    md=["# 2026 Titled Tuesday test dataset", "",f"Built at: {summary['built_at']}","",
        "Targets are event/game records; sample features and labels are stored separately.","",
        "| Split | Views | Packed games |", "|---|---:|---:|"]
    for split in ("test","seen","review"):
        counts=split_counts[split]
        md.append(f"| {split} | {counts['views']} | {counts['unique_games']} |")
    md.extend(["",f"Target games in master: {len(targets)}",
        f"Double views: {summary['coverage']['double_view_games']}",
        f"Single views: {summary['coverage']['single_view_games']}",
        f"Zero views: {summary['coverage']['zero_view_games']}",
        f"Usable views: {summary['coverage']['usable_views']}","",
        "No model fitting or prediction is performed by this data build."])
    (reports/"dataset_summary.md").write_text("\n".join(md)+"\n")
    manifest={"dataset_version":"tt2026_v1","rating_policy":"lagged_both_v1",
        "feature_shape":[16,7],"feature_dtype":"float32","history_length":15,
        "cutoff_date_utc":"2026-12-20","split_statuses":["test","seen","review"],
        "config_sha256":sha256(config_path) if config_path else None,
        "git_commit":subprocess.run(["git","rev-parse","HEAD"],cwd=ROOT,text=True,
            capture_output=True).stdout.strip() or None,
        "targets":len(targets),"samples":len(samples),"built_at":summary["built_at"],"files":{}}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name not in ("dataset_manifest.json","checksums.sha256"):
            manifest["files"][str(path.relative_to(out))]={"bytes":path.stat().st_size,"sha256":sha256(path)}
    (out/"dataset_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    with (out/"checksums.sha256").open("w",encoding="utf-8") as f:
        for rel,meta in manifest["files"].items(): f.write(f"{meta['sha256']}  {rel}\n")
    return summary

def verify_dataset(output_root):
    out=Path(output_root); manifest=json.loads((out/"dataset_manifest.json").read_text())
    sample_index=pd.read_parquet(out/"metadata"/"sample_index.parquet")
    labels=pd.read_parquet(out/"labels"/"sample_labels.parquet")
    if sample_index["sample_id"].duplicated().any() or labels["sample_id"].duplicated().any():
        raise ValueError("duplicate sample_id")
    if set(sample_index.sample_id)!=set(labels.sample_id): raise ValueError("feature/label sample IDs differ")
    if len(labels):
        joined=sample_index[["sample_id","game_id","target_player_id","perspective"]].merge(
            labels,on="sample_id",suffixes=("_feature","_label"),validate="one_to_one")
        for col in ("game_id","target_player_id","perspective"):
            if not (joined[col+"_feature"]==joined[col+"_label"]).all():
                raise ValueError("label/sample identity mismatch: "+col)
    all_games=set()
    for split in ("test","seen","review"):
        rows=sample_index[sample_index.split==split].sort_values("view_index")
        path=out/"samples"/(split+".bin")
        expected=len(rows)*16*7*4
        if path.stat().st_size!=expected: raise ValueError(("feature byte count",split,path.stat().st_size,expected))
        if len(rows):
            features=np.memmap(path,dtype="<f4",mode="r",shape=(len(rows),16,7))
            if not np.isfinite(features).all(): raise ValueError("non-finite feature "+split)
            if not np.all(features[:,15,2:5]==0): raise ValueError("target-result leak "+split)
            if set(map(int,rows.history_game_ids.map(len)))!={15}: raise ValueError("wrong history length "+split)
            if list(map(int,rows.view_index))!=list(range(len(rows))): raise ValueError("bad view index "+split)
            if any(set(ids).intersection({int(g)}) for ids,g in zip(rows.history_game_ids,rows.game_id)):
                raise ValueError("target included in own history "+split)
            if any(any(end>=int(start) for end in ends) for ends,start in zip(rows.history_end_times,rows.target_start_time)):
                raise ValueError("history ends after target start "+split)
            if any(int(source)>=int(start) for source,start in zip(rows.player_rating_source_end_time,rows.target_start_time)):
                raise ValueError("self rating source is not pregame "+split)
            if any(int(source)>=int(start) for source,start in zip(rows.opponent_rating_source_end_time,rows.target_start_time)):
                raise ValueError("opponent rating source is not pregame "+split)
            if not (rows.rating_policy=="lagged_both_v1").all(): raise ValueError("wrong rating policy "+split)
            for gid,group in rows.groupby("game_id",sort=False):
                if len(group)!=2: continue
                white=group[group.perspective=="white"]
                black=group[group.perspective=="black"]
                if len(white)!=1 or len(black)!=1: raise ValueError(("bad double view",split,gid))
                wx=features[int(white.iloc[0].view_index),15]
                bx=features[int(black.iloc[0].view_index),15]
                if not np.isclose(wx[0],-bx[0]) or not np.isclose(wx[1],bx[1]) or not np.allclose(wx[5:7],bx[5:7]):
                    raise ValueError(("view symmetry",split,gid))
        ids=set(map(int,rows.game_id))
        if all_games&ids: raise ValueError("game crosses test/seen/review splits")
        all_games.update(ids)
    if not labels.label_wdl.isin([0,1,2]).all(): raise ValueError("bad WDL label")
    games_path=out/"metadata"/"games.parquet"
    target_master=pd.read_parquet(games_path)
    if len(target_master):
        if (target_master.split.isin(["test","seen","review"]) &
            target_master.start_time_utc.notna() &
            ~target_master.start_time_utc.between(
                int(datetime(2026,1,1,tzinfo=UTC).timestamp()),
                int(datetime(2027,1,1,tzinfo=UTC).timestamp()),inclusive="left")).any():
            raise ValueError("TT target outside 2026")
    for rel,meta in manifest["files"].items():
        path=out/rel
        if not path.is_file() or path.stat().st_size!=meta["bytes"] or sha256(path)!=meta["sha256"]:
            raise ValueError("manifest mismatch: "+rel)
    return {"status":"PASS","target_games":manifest["targets"],"views":manifest["samples"],
        "sample_files":3,"label_rows":len(labels),"files_verified":len(manifest["files"])}
