"""Four-card, resumable scheduler for 0/5/10-game history ablations."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data_processing.pack import readbin
from train_transformer.T_P_model.ablation_report import write_report
from train_transformer.T_P_model.fit import WDL,predict

CARDS=("A","B","C","D")
WEIGHT_CODES=("U","L","E","C")
WEIGHTS={"U":"uniform","L":"linear","E":"exp","C":"cut2300"}
HISTORIES=(15,10,5,0)
EXPECTED_GAMES=7724
EXPECTED_VIEWS=8993


def now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path)
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(value,indent=2)+"\n")
    temp.replace(path)


def load_config(path):
    return json.loads(Path(path).read_text())


def model_id(series,history,weight):
    return f"{series}{history}{weight}"


def checkpoint_path(config,model):
    series=model[0]
    history=int(model[1:-1])
    mode=WEIGHTS[model[-1]]
    if history==15:
        return Path(config["series"][series]["old_run"])/mode/"model.pt"
    return Path(config["output_root"])/model/"model.pt"


def score_path(config,model):
    series=model[0]
    history=int(model[1:-1])
    mode=WEIGHTS[model[-1]]
    if history==15:
        name="validation_scores" if series=="T" else "validation_scores_full_2025_tt"
        return Path(config["series"][series]["old_run"])/mode/name
    return Path(config["output_root"])/model/"validation_scores"


def _expected_white(data):
    side=data["side"].astype(np.int64)
    y=data["y"].astype(np.int64)
    return np.where(side==0,y,2-y).astype(np.int64)


def validate_inputs(config):
    root=Path.cwd()
    for series in ("T","P"):
        cfg=config["series"][series]
        train_path=root/cfg["train"]
        selection_path=root/cfg["selection_valid"]
        if not train_path.is_file() or not selection_path.is_file():
            raise FileNotFoundError(f"missing {series} training or selection-validation pack")
        train=readbin(train_path)
        valid=readbin(selection_path)
        if len(train)!=cfg["train_views"]:
            raise ValueError(f"{series} training view count changed: {len(train)}")
        games=len(np.unique(valid["g"]))
        if len(valid)!=cfg["selection_valid_views"] or games!=cfg["selection_valid_games"]:
            raise ValueError(f"{series} selection-validation size changed: {games}/{len(valid)}")
    full=readbin(root/config["validation_scoring"])
    full_keys=pd.MultiIndex.from_arrays((full["g"],full["side"]))
    if len(full)!=EXPECTED_VIEWS or len(np.unique(full["g"]))!=EXPECTED_GAMES:
        raise ValueError("full 2025 TT scoring set is not 7,724 games / 8,993 views")
    if full_keys.has_duplicates:
        raise ValueError("duplicate full-validation (g,side) key")
    return full


def _legacy_score_dir(config,series,weight):
    mode=WEIGHTS[weight]
    run=Path(config["series"][series]["old_run"])/mode
    return run/("validation_scores" if series=="T" else "validation_scores_full_2025_tt")


def validate_legacy_15(config,valid):
    """Verify each old 15-token checkpoint reproduces its saved full-val output."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results=[]
    side=valid["side"].astype(np.int64)
    expected_y=_expected_white(valid)
    for series in ("T","P"):
        cfg=config["series"][series]
        for weight in WEIGHT_CODES:
            model_name=model_id(series,15,weight)
            checkpoint=Path(cfg["old_run"])/WEIGHTS[weight]/"model.pt"
            saved_path=_legacy_score_dir(config,series,weight)/"views.parquet"
            if not checkpoint.is_file() or not saved_path.is_file():
                raise FileNotFoundError(f"missing 15-game checkpoint or score: {model_name}")
            ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
            meta=ck.get("meta",{})
            history=int(meta.get("history_length",15))
            if history!=15 or meta.get("model_size")!=cfg["model_size"]:
                raise ValueError(f"old checkpoint mapping failed for {model_name}")
            count=sum(p.numel() for p in WDL(cfg["model_size"],15).parameters())
            if count!=cfg["params"] or meta.get("params")!=count:
                raise ValueError(f"parameter-count mapping failed for {model_name}")
            model=WDL(cfg["model_size"],history).eval()
            model.load_state_dict(ck["model"])
            mu,sd=[np.array(meta[k],dtype="f4") for k in ("mu","sd")]
            prob=predict(model,valid,mu,sd,"cpu",1024)
            black=side==1
            prob[black]=prob[black][:,::-1]
            actual=pd.DataFrame({"g":valid["g"].astype(np.int64),
                "side":side,"eid":valid["eid"].astype(np.int64),
                "t":valid["t"].astype(np.int64),"y_white":expected_y,
                "pW":prob[:,0],"pD":prob[:,1],"pL":prob[:,2]})
            actual=actual.sort_values(["g","side"]).reset_index(drop=True)
            saved=pd.read_parquet(saved_path).sort_values(["g","side"]).reset_index(drop=True)
            for col in ("g","side","eid","t","y_white"):
                if not np.array_equal(actual[col].to_numpy(),saved[col].to_numpy()):
                    raise ValueError(f"15-game output key/label changed for {model_name}: {col}")
            delta=np.abs(actual[["pW","pD","pL"]].to_numpy()-
                         saved[["pW","pD","pL"]].to_numpy())
            max_error=float(delta.max())
            if max_error>1e-6:
                raise ValueError(f"15-game score did not reproduce for {model_name}: {max_error}")
            results.append({"model_id":model_name,"max_probability_abs_error":max_error,
                            "views":len(actual),"games":len(np.unique(actual["g"]))})
    return results


def discover_idle_v100s():
    allowlist=ROOT/"configs/machine/ar3_v100_uuids.json"
    if not allowlist.is_file():raise FileNotFoundError("machine-local V100 UUID allowlist is missing")
    expected=json.loads(allowlist.read_text()).get("v100_uuids",[])
    if len(expected)!=4 or len(set(expected))!=4:raise RuntimeError("allowlist must contain four unique V100 UUIDs")
    result=subprocess.run(["nvidia-smi","--query-gpu=uuid,name,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits"],check=True,capture_output=True,text=True)
    inventory={}
    for line in result.stdout.splitlines():
        parts=[x.strip() for x in line.split(",")]
        if len(parts)==4:inventory[parts[0]]=(parts[1],int(parts[2]),int(parts[3]))
    if any(uid not in inventory or "Tesla V100-PCIE-16GB" not in inventory[uid][0] for uid in expected):
        raise RuntimeError("an allowlisted UUID is missing or is not a Tesla V100")
    v100=[(uid,*inventory[uid]) for uid in expected]
    busy=[x for x in v100 if x[2]>0 or x[3]>128]
    if busy:
        raise RuntimeError("V100s are not idle: "+repr(busy))
    running=subprocess.run(["nvidia-smi","--query-compute-apps=pid,gpu_uuid",
        "--format=csv,noheader"],check=True,capture_output=True,text=True)
    lines=[x.strip() for x in running.stdout.splitlines()
           if x.strip() and "No running processes found" not in x]
    if lines:
        raise RuntimeError("compute processes are already running: "+"; ".join(lines))
    return expected


def fingerprint_inputs(config):
    paths={}
    for series in ("T","P"):
        for key in ("train","selection_valid"):
            path=str(Path(config["series"][series][key]))
            paths[path]=sha256(path)
    final=str(Path(config["validation_scoring"]))
    paths[final]=sha256(final)
    return paths


def code_version(config_path):
    h=hashlib.sha256()
    for path in ("train_transformer/T_P_model/model.py","train_transformer/T_P_model/fit.py",
                 "train_transformer/T_P_model/history_ablation.py",
                 "train_transformer/T_P_model/ablation_report.py","evaluation/score.py",str(config_path)):
        p=Path(path)
        h.update(path.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _matching_complete(config,model,train_hash,valid_hash,version):
    out=Path(config["output_root"])/model
    try:
        meta=json.loads((out/"meta.json").read_text())
        complete=json.loads((out/"completion.json").read_text())
    except (OSError,ValueError):
        return False
    series=model[0]
    history=int(model[1:-1])
    weight=WEIGHTS[model[-1]]
    cfg=config["series"][series]
    return bool(complete.get("status")=="complete" and complete.get("model_id")==model
        and (out/"model.pt").is_file() and meta.get("model_id")==model
        and meta.get("history_length")==history and meta.get("model_size")==cfg["model_size"]
        and meta.get("mode")==weight and meta.get("seed")==config["seed"]
        and meta.get("train_sha256")==train_hash and meta.get("valid_sha256")==valid_hash
        and meta.get("train_path")==cfg["train"]
        and meta.get("valid_path")==cfg["selection_valid"]
        and meta.get("N")==cfg["train_views"] and meta.get("params")==cfg["params"]
        and meta.get("batch")==cfg["batch"] and meta.get("epochs")==config["epochs"]
        and meta.get("code_version")==version)


def _score_is_complete(path):
    path=Path(path)
    try:
        summary=json.loads((path/"summary.json").read_text())
        return (summary.get("games")==EXPECTED_GAMES and summary.get("views")==EXPECTED_VIEWS
            and (path/"views.parquet").is_file() and (path/"games.parquet").is_file())
    except (OSError,ValueError):
        return False


def _archive_incomplete(path):
    path=Path(path)
    if not path.exists():
        return
    suffix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+f".{os.getpid()}"
    dest=path.with_name(path.name+".incomplete."+suffix)
    path.rename(dest)


def _run_one(config,model,card,gpu,fingerprints,version):
    series=model[0]
    history=int(model[1:-1])
    weight_code=model[-1]
    weight=WEIGHTS[weight_code]
    cfg=config["series"][series]
    train_path=str(cfg["train"])
    selection_path=str(cfg["selection_valid"])
    final_valid=str(config["validation_scoring"])
    train_hash=fingerprints[train_path]
    selection_hash=fingerprints[selection_path]
    out=Path(config["output_root"])/model
    score=out/"validation_scores"
    log_path=Path(config["log_root"])/(model+".log")
    status_path=out/"ablation-status.json"
    out.mkdir(parents=True,exist_ok=True)
    log_path.parent.mkdir(parents=True,exist_ok=True)
    base_status={"model_id":model,"card":card,"gpu_uuid":gpu,"updated_at":now()}
    env=os.environ.copy()
    env.update({"CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_VISIBLE_DEVICES":gpu,
                "OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
                "CUBLAS_WORKSPACE_CONFIG":":4096:8"})
    per_model_config=Path(__file__).parent/"configs"/f"{series}_{history}_{weight_code}.json"
    fit_cmd=[sys.executable,"-u","-m","train_transformer.T_P_model.run_model",str(per_model_config),
        "--device","cuda:0","--code-version",version,"--resume"]
    with log_path.open("a",encoding="utf-8") as log:
        log.write(f"\n[{now()}] model={model} card={card} gpu={gpu} stage=fit\n")
        try:
            if _matching_complete(config,model,train_hash,selection_hash,version):
                log.write("matching completed checkpoint; skip training\n")
                fit_rc=0
            else:
                atomic_json(status_path,{**base_status,"status":"training","stage":"fit"})
                fit_rc=subprocess.run(fit_cmd,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
            if fit_rc:
                atomic_json(status_path,{**base_status,"status":"failed","stage":"fit",
                    "return_code":fit_rc,"finished_at":now()})
                return {"model_id":model,"status":"failed","stage":"fit","return_code":fit_rc}
            if not _score_is_complete(score):
                _archive_incomplete(score)
                temp=out/("validation_scores.tmp."+str(os.getpid()))
                _archive_incomplete(temp)
                atomic_json(status_path,{**base_status,"status":"scoring","stage":"score"})
                score_cmd=[sys.executable,"-u","-m","evaluation.score",str(out/"model.pt"),
                    final_valid,str(temp),"--device","cpu"]
                log.write(f"[{now()}] stage=score validation={final_valid}\n")
                score_rc=subprocess.run(score_cmd,stdout=log,stderr=subprocess.STDOUT,env=env).returncode
                if score_rc:
                    atomic_json(status_path,{**base_status,"status":"failed","stage":"score",
                        "return_code":score_rc,"finished_at":now()})
                    return {"model_id":model,"status":"failed","stage":"score","return_code":score_rc}
                if not _score_is_complete(temp):
                    atomic_json(status_path,{**base_status,"status":"failed","stage":"score_verify",
                        "return_code":1,"finished_at":now()})
                    return {"model_id":model,"status":"failed","stage":"score_verify","return_code":1}
                temp.rename(score)
            atomic_json(status_path,{**base_status,"status":"scored","stage":"complete",
                "finished_at":now(),"checkpoint":str(out/"model.pt"),
                "validation_scores":str(score)})
            print(f"COMPLETE {model} on card {card} ({gpu})",flush=True)
            return {"model_id":model,"status":"scored","card":card,"gpu_uuid":gpu}
        except Exception as exc:
            with log_path.open("a",encoding="utf-8") as error_log:
                error_log.write(f"[{now()}] worker exception: {type(exc).__name__}: {exc}\n")
            atomic_json(status_path,{**base_status,"status":"failed","stage":"worker",
                "error":f"{type(exc).__name__}: {exc}","finished_at":now()})
            return {"model_id":model,"status":"failed","stage":"worker","error":str(exc)}


def _registry_rows(config,fingerprints):
    rows=[]
    output_root=Path(config["output_root"])
    for series in ("T","P"):
        series_cfg=config["series"][series]
        for history in HISTORIES:
            for code in WEIGHT_CODES:
                model=model_id(series,history,code)
                mode=WEIGHTS[code]
                if history==15:
                    old=Path(series_cfg["old_run"])/mode
                    checkpoint=old/"model.pt"
                    score=(old/("validation_scores" if series=="T" else
                                "validation_scores_full_2025_tt"))
                    status="old_scored" if _score_is_complete(score) else "old_score_missing"
                    card="legacy"
                else:
                    out=output_root/model
                    checkpoint=out/"model.pt"
                    score=out/"validation_scores"
                    try: status=json.loads((out/"ablation-status.json").read_text())["status"]
                    except (OSError,ValueError,KeyError): status="pending"
                    card=next((k for k,v in config["card_queues"].items() if model in v),None)
                try: checkpoint_hash=sha256(checkpoint) if checkpoint.is_file() else ""
                except OSError: checkpoint_hash=""
                row={"model_id":model,"series":series,"history_length":history,
                    "weight_code":code,"weight_mode":mode,"model_size":series_cfg["model_size"],
                    "legacy_alias":"B3" if model=="T0L" else "",
                    "params":series_cfg["params"],"train_views":series_cfg["train_views"],
                    "train_path":series_cfg["train"],
                    "train_sha256":fingerprints.get(str(series_cfg["train"]),""),
                    "selection_valid_path":series_cfg["selection_valid"],
                    "selection_valid_games":series_cfg["selection_valid_games"],
                    "selection_valid_views":series_cfg["selection_valid_views"],
                    "code_version":fingerprints.get("code_version",""),
                    "legacy_run":str(Path(series_cfg["old_run"])/mode) if history==15 else "",
                    "checkpoint_path":str(checkpoint),"checkpoint_sha256":checkpoint_hash,
                    "validation_score_path":str(score),"status":status,"card":card}
                rows.append(row)
    return rows


def write_registry(config,fingerprints):
    root=Path(config["report_root"])
    root.mkdir(parents=True,exist_ok=True)
    rows=_registry_rows(config,fingerprints)
    path=root/"model_registry.csv"
    temp=path.with_name(path.name+".tmp")
    with temp.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temp.replace(path)
    return rows


def preflight(config,verify_gpu=False):
    valid=validate_inputs(config)
    reproduce=validate_legacy_15(config,valid)
    gpus=discover_idle_v100s() if verify_gpu else None
    return {"full_validation_games":len(np.unique(valid["g"])),
            "full_validation_views":len(valid),"legacy_15_reproductions":reproduce,
            "v100_uuids":gpus}


def run(config,config_path):
    started_at=now()
    root=Path.cwd()
    lock_path=root/"runs"/"ablation_seed42.lock"
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    lock=lock_path.open("a+")
    try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError as exc: raise RuntimeError("history ablation queue is already active") from exc
    pre=preflight(config,verify_gpu=True)
    print("PREFLIGHT_PASS",json.dumps(pre),flush=True)
    fingerprints=fingerprint_inputs(config)
    version=code_version(config_path)
    report_root=Path(config["report_root"])
    report_root.mkdir(parents=True,exist_ok=True)
    fingerprint_report={**fingerprints,"code_version":version}
    (report_root/"input_fingerprints.json").write_text(json.dumps(fingerprint_report,indent=2)+"\n")
    write_registry(config,fingerprint_report)
    gpu_by_card=dict(zip(CARDS,pre["v100_uuids"]))
    results=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(_run_card,config,card,gpu_by_card[card],fingerprints,version):card
                 for card in CARDS}
        for future in as_completed(futures):
            card=futures[future]
            try: results.extend(future.result())
            except Exception as exc:
                results.append({"card":card,"status":"failed","error":f"{type(exc).__name__}: {exc}"})
                print("CARD_FAILED",card,repr(exc),flush=True)
    write_registry(config,fingerprint_report)
    rows=write_report(config)
    failures=[x for x in results if x.get("status")!="scored"]
    atomic_json(report_root/"run_results.json",{
        "started_at":started_at,"finished_at":now(),"expected_new_models":24,
        "new_models_scored":sum(x.get("status")=="scored" for x in results),
        "all_32_scored":sum(r.get("status")=="scored" for r in rows),
        "failures":failures,"cards":results})
    print("QUEUE_FINISHED",json.dumps({"new_scored":sum(x.get("status")=="scored" for x in results),
        "total_scored":sum(r.get("status")=="scored" for r in rows),"failures":failures}),flush=True)
    return 1 if failures else 0


def _run_card(config,card,gpu,fingerprints,version):
    queue=config["card_queues"][card]
    print("CARD_START",card,gpu,queue,flush=True)
    results=[]
    for model in queue:
        try:
            results.append(_run_one(config,model,card,gpu,fingerprints,version))
        except Exception as exc:
            out=Path(config["output_root"])/model
            try:
                out.mkdir(parents=True,exist_ok=True)
                atomic_json(out/"ablation-status.json",{"model_id":model,"card":card,
                    "gpu_uuid":gpu,"status":"failed","stage":"scheduler",
                    "error":f"{type(exc).__name__}: {exc}","finished_at":now()})
            except OSError:
                pass
            results.append({"model_id":model,"status":"failed","stage":"scheduler",
                            "error":f"{type(exc).__name__}: {exc}"})
            print("MODEL_FAILED",model,repr(exc),"continuing card",card,flush=True)
    return results


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("preflight","run","report"))
    parser.add_argument("--config",default="train_transformer/T_P_model/configs/history_ablation_seed42.json")
    args=parser.parse_args()
    config=load_config(args.config)
    if args.command=="preflight":
        print(json.dumps(preflight(config,verify_gpu=True),indent=2))
        return 0
    if args.command=="report":
        prior=Path(config["report_root"])/"input_fingerprints.json"
        if prior.is_file():
            fingerprints=json.loads(prior.read_text())
        else:
            fingerprints={**fingerprint_inputs(config),"code_version":code_version(args.config)}
        write_registry(config,fingerprints)
        rows=write_report(config)
        print(json.dumps({"scored":sum(r["status"]=="scored" for r in rows),"total":len(rows)},indent=2))
        return 0
    return run(config,args.config)


if __name__=="__main__":
    raise SystemExit(main())
