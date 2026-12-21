"""Build isolated development, validation, and final packs for the 500-player pilot."""
import argparse
import json
import os
import shutil
import sqlite3
from datetime import datetime,timezone
from pathlib import Path

from data_processing.pack import pack,readbin
from data_processing.rating_history import build_history,build_proxy

ROOT=Path(__file__).resolve().parents[2]

def absolute(path):
    p=Path(path)
    return p if p.is_absolute() else ROOT/p

def inspect_years(path):
    data=readbin(path)
    result={}
    for year,start,end in ((2024,"2024-01-01","2025-01-01"),
                           (2025,"2025-01-01","2026-01-01")):
        lo,hi=(int(datetime.fromisoformat(x+"T00:00:00+00:00").timestamp()) for x in (start,end))
        mask=(data["t"]>=lo)&(data["t"]<hi)
        result[str(year)]={"samples":int(mask.sum()),
            "unique_target_games":int(len(set(map(int,data["g"][mask])))),
            "players":int(len(set(map(int,data["pid"][mask]))))}
    return result

def pack_one(db,out,policy,target_split):
    out=Path(out)
    if out.exists():
        meta_path=out/"pack.json"
        if not meta_path.exists(): raise FileExistsError("incomplete pack exists: "+str(out))
        meta=json.loads(meta_path.read_text())
        if meta.get("rating_policy")!=policy or meta.get("target_split")!=target_split:
            raise ValueError("existing pilot pack has incompatible metadata: "+str(out))
        print("pilot pack already complete",out,flush=True)
        return
    pack(argparse.Namespace(db=str(db),out=out,pre=None,events=None,blocked=None,
        rating_policy=policy,target_split=target_split))

def build(config_path):
    cfg=json.loads(absolute(config_path).read_text())
    source=absolute(cfg["pilot_index"]); db=absolute(cfg["working_index"])
    if not source.is_file(): raise FileNotFoundError(source)
    if not db.exists():
        db.parent.mkdir(parents=True,exist_ok=True)
        temp=db.with_name(db.name+f".copying-{os.getpid()}")
        shutil.copy2(source,temp)
        check=sqlite3.connect(temp)
        integrity=check.execute("PRAGMA quick_check").fetchone()[0]
        check.close()
        if integrity!="ok": raise ValueError("copied pilot index failed quick_check: "+integrity)
        temp.replace(db)
        print("copied pilot index to isolated working DB",db,flush=True)
    c=sqlite3.connect(db)
    players=c.execute("SELECT count(*) FROM players WHERE coalesce(is_core_player,1)=1").fetchone()[0]
    games=c.execute("SELECT count(*) FROM games").fetchone()[0]
    if players!=500: raise ValueError(f"expected 500 core players, found {players}")
    c.close()
    build_history(db)
    build_proxy(db,cfg["rating_policy_train"],cfg["final_train_start"],cfg["final_train_end_exclusive"])
    build_proxy(db,cfg["rating_policy_validation"],cfg["validation_start"],cfg["validation_end_exclusive"])
    root=absolute(cfg["output_root"])
    dev_train=root/"development"/"train"
    validation=root/"development"/"validation"
    final_train=root/"final_train"
    pack_one(db,dev_train,cfg["rating_policy_train"],"development")
    pack_one(db,validation,cfg["rating_policy_validation"],"validation")
    pack_one(db,final_train,cfg["rating_policy_train"],"full2024_2025")
    summary={"dataset_version":cfg["dataset_version"],"players":players,"indexed_games":games,
        "training_policy":cfg["rating_policy_train"],"validation_policy":cfg["rating_policy_validation"],
        "development_train_by_year":inspect_years(dev_train/"train.bin"),
        "final_train_by_year":inspect_years(final_train/"train.bin"),
        "validation_samples":len(readbin(validation/"valid.bin")),
        "validation_counts":json.loads((validation/"counts.json").read_text()),
        "built_at":datetime.now(timezone.utc).isoformat()}
    report=absolute("reports/pilot500-40k.json")
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2),flush=True)
    return summary

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,default=Path("configs/data/pilot_500.json"))
    build(parser.parse_args().config)

if __name__=="__main__": main()
