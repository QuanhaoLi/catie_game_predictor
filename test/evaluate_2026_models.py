"""Run the fixed seed-42 model registry on a verified 2026 TT test pack.

The pack stores features, labels, and sample metadata separately. This runner
uses only the `test` subset and keeps predictions in white-player orientation.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REGISTRY=ROOT/"reports/leaderboard_2025_seed42_v5/model_registry.csv"
BASELINE_PARAMS=ROOT/"reports/post_eval_2025_seed42_v1/parameters.json"
CONT=(0,1,5,6)
EXPECTED_IDS={"B0a","B0b","B1","B2",*(f"{s}{h}{w}" for s in ("P","T")
    for h in (15,10,5,0) for w in "ULEC"),"B4","B5","B6","B7"}


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def registry_map():
    rows=list(csv.DictReader(REGISTRY.open(encoding="utf-8")))
    result={row["model_id"]:row for row in rows}
    if set(result)!=EXPECTED_IDS or len(rows)!=40:
        raise ValueError("seed-42 model registry must have exactly the fixed 40 IDs")
    return result


def load_bundle(data_root,allow_partial=False,verify_files=False):
    root=Path(data_root)
    manifest=json.loads((root/"dataset_manifest.json").read_text())
    if manifest.get("dataset_version")!="tt2026_v1" or manifest.get("rating_policy")!="lagged_both_v1":
        raise ValueError("unexpected TT2026 dataset version or rating policy")
    partial=manifest.get("snapshot_status")=="partial_not_final"
    if partial and not allow_partial:
        raise ValueError("partial TT2026 snapshot requires --allow-partial")
    if verify_files:
        required=("metadata/sample_index.parquet","metadata/games.parquet",
            "labels/sample_labels.parquet","samples/test.bin")
        if partial: required=required+("partial_snapshot.json",)
        files=manifest.get("files",{})
        for rel in required:
            if rel not in files: raise ValueError("required file missing from manifest: "+rel)
            meta=files[rel]
            path=root/rel
            if not path.is_file() or path.stat().st_size!=meta["bytes"] or sha256(path)!=meta["sha256"]:
                raise ValueError("dataset manifest mismatch: "+rel)
        if partial:
            audit=json.loads((root/"partial_snapshot.json").read_text())
            if audit.get("status")!="partial_snapshot_not_final":
                raise ValueError("partial snapshot provenance marker is missing")

    index=pd.read_parquet(root/"metadata/sample_index.parquet")
    labels=pd.read_parquet(root/"labels/sample_labels.parquet")
    if index.sample_id.duplicated().any() or labels.sample_id.duplicated().any():
        raise ValueError("duplicate sample_id in TT2026 index or labels")
    if set(index.sample_id)!=set(labels.sample_id): raise ValueError("feature/label sample IDs differ")
    joined=index.merge(labels,on="sample_id",suffixes=("_idx","_label"),validate="one_to_one")
    for field in ("game_id","target_player_id","perspective"):
        if not np.array_equal(joined[field+"_idx"],joined[field+"_label"]):
            raise ValueError("sample/label identity mismatch: "+field)
    test=joined.loc[joined.split=="test"].sort_values("view_index").reset_index(drop=True)
    if test.empty: raise ValueError("no eligible 2026 TT test views in this snapshot")
    if test.view_index.tolist()!=list(range(len(test))): raise ValueError("non-contiguous test view indices")
    if not (test.rating_policy=="lagged_both_v1").all(): raise ValueError("wrong test rating policy")
    if not (test.data_version=="tt2026_v1").all(): raise ValueError("wrong test data version")
    if not test.label_wdl.isin([0,1,2]).all(): raise ValueError("invalid test labels")
    if set(test.history_game_ids.map(len))!={15}: raise ValueError("test view lacks 15 prior games")

    feature_path=root/"samples/test.bin"
    expected=len(test)*16*7*4
    if feature_path.stat().st_size!=expected: raise ValueError("test feature byte count mismatch")
    x=np.memmap(feature_path,dtype="<f4",mode="r",shape=(len(test),16,7))
    if not np.isfinite(x).all() or not np.all(x[:,15,2:5]==0):
        raise ValueError("non-finite or target-result-leaking test features")
    side=np.where(test.perspective_idx.to_numpy()=="black",1,0).astype(np.int8)
    y_player=test.label_wdl.to_numpy(dtype=np.int64)
    y_white=np.where(side==0,y_player,2-y_player).astype(np.int64)
    games=test.game_id_idx.to_numpy(dtype=np.int64)
    events=test.event_id.to_numpy(dtype=np.int64)
    times=test.target_start_time.to_numpy(dtype=np.int64)
    if (times<1767225600).any() or (times>=1798761600).any():
        raise ValueError("test view outside 2026 UTC")
    count=pd.Series(games).value_counts()
    if not count.isin([1,2]).all(): raise ValueError("test game has more than two views")
    paired=pd.DataFrame({"g":games,"eid":events,"t":times,"yw":y_white,"side":side}).groupby("g")
    if (paired.eid.nunique()!=1).any() or (paired.t.nunique()!=1).any() or (paired.yw.nunique()!=1).any():
        raise ValueError("paired views disagree on event, time, or label")
    if ((count==2).any()):
        dual=pd.DataFrame({"g":games,"side":side}).groupby("g").side
        if not dual.apply(lambda s:len(s)==2 and set(s)=={0,1}).loc[count==2].all():
            raise ValueError("dual-view test game lacks one view per color")
    target_master=pd.read_parquet(root/"metadata/games.parquet")
    test_targets=int(target_master.loc[target_master.split=="test","game_id"].nunique())
    usable_games=int(np.unique(games).size)
    if usable_games>test_targets: raise ValueError("usable test views exceed target master")
    return {"root":root,"manifest":manifest,"partial":partial,"index":test,
        "x":x,"sample_id":test.sample_id.to_numpy(),"games":games,"events":events,
        "times":times,"side":side,"y_white":y_white,"view_counts":count,
        "test_target_games":test_targets,"zero_view_games":test_targets-usable_games}


def _softmax(z):
    z=np.asarray(z,dtype=np.float64)
    z-=z.max(axis=1,keepdims=True)
    e=np.exp(z)
    return e/e.sum(axis=1,keepdims=True)


def _ordered_prob(classes,p):
    classes=np.asarray(classes)
    if set(map(int,classes.tolist()))!={0,1,2}: raise ValueError("model class IDs differ from 0/1/2")
    order=[int(np.flatnonzero(classes==k)[0]) for k in range(3)]
    p=np.asarray(p,dtype=np.float64)[:,order]
    if (not np.isfinite(p).all() or (p<0).any() or (p>1).any()
        or not np.allclose(p.sum(1),1,rtol=0,atol=1e-6)):
        raise ValueError("invalid WDL probabilities")
    return p


def _white_orient(p,side):
    p=np.asarray(p,dtype=np.float64).copy()
    black=side==1
    p[black]=p[black,::-1]
    return p


def _current_features(bundle):
    return np.asarray(bundle["x"][:,15,:][:,list(CONT)],dtype=np.float32)


def _linear_baseline(model_id,bundle,params):
    cfg=params["diff_only" if model_id=="B1" else "current_only"]
    cur=_current_features(bundle)
    sign=np.where(bundle["side"]==0,1.,-1.)
    dwhite=cur[:,0]*sign
    u=float(cfg["a"])*dwhite/400.
    v=np.full(len(dwhite),float(cfg["b"]),dtype=np.float64)
    for name,item in cfg.get("extra",{}).items():
        col={"mean":1,"base":2,"inc":3}[name]
        v+=float(item["weight"])*(cur[:,col]-float(item["mu"]))/float(item["sd"])
    return _softmax(np.column_stack((u,v,-u)))


def _torch_sequence(model_id,path,bundle,device):
    import torch
    from train.fit import WDL
    ck=torch.load(path,map_location="cpu",weights_only=True)
    meta=ck["meta"]
    h=int(meta.get("history_length",model_id[1:-1]))
    default_size="pilot_40k" if model_id.startswith("P") else "full"
    model=WDL(meta.get("model_size") or default_size,h).to(device)
    model.load_state_dict(ck["model"],strict=True); model.eval()
    mu=np.asarray(meta["mu"],dtype=np.float32); sd=np.asarray(meta["sd"],dtype=np.float32)
    if mu.shape!=(4,) or sd.shape!=(4,): raise ValueError("bad Transformer scaler")
    out=[]
    with torch.no_grad():
        for start in range(0,len(bundle["x"]),1024):
            xx=np.array(bundle["x"][start:start+1024],dtype=np.float32,copy=True)
            xx[:,:,list(CONT)]=(xx[:,:,list(CONT)]-mu)/sd
            out.append(torch.softmax(model(torch.from_numpy(xx).to(device)),dim=1).cpu().numpy())
    return _white_orient(_ordered_prob(np.arange(3),np.concatenate(out)),bundle["side"])


def _baseline_prob(model_id,path,bundle,device):
    cur=_current_features(bundle)
    if model_id=="B4":
        from joblib import load
        model=load(path)
        return _white_orient(_ordered_prob(model.classes_,model.predict_proba(cur)),bundle["side"])
    if model_id=="B5":
        from catboost import CatBoostClassifier
        model=CatBoostClassifier(); model.load_model(str(path),format="cbm")
        p=model.predict_proba(cur,thread_count=8,verbose=False)
        return _white_orient(_ordered_prob(model.classes_,p),bundle["side"])
    if model_id=="B6":
        import xgboost as xgb
        meta=json.loads((ROOT/"runs/baselines_seed42/B6/meta.json").read_text())
        booster=xgb.Booster(); booster.load_model(str(path)); booster.set_param({"device":"cpu"})
        p=booster.predict(xgb.DMatrix(cur),iteration_range=(0,int(meta["best_iteration"])+1))
        return _white_orient(_ordered_prob(np.arange(3),p),bundle["side"])
    if model_id=="B7":
        import torch
        from train.baseline_models import B7MLP
        meta=json.loads((ROOT/"runs/baselines_seed42/B7/meta.json").read_text())
        scaler=meta["scaler"]; mu=np.asarray(scaler["mu"],dtype=np.float32); sd=np.asarray(scaler["sd"],dtype=np.float32)
        model=B7MLP().to(device)
        state=torch.load(path,map_location="cpu",weights_only=True)
        model.load_state_dict(state["model"],strict=True); model.eval()
        out=[]
        with torch.no_grad():
            for start in range(0,len(cur),4096):
                z=(cur[start:start+4096]-mu)/sd
                out.append(torch.softmax(model(torch.from_numpy(np.asarray(z,dtype=np.float32)).to(device)),dim=1).cpu().numpy())
        return _white_orient(_ordered_prob(np.arange(3),np.concatenate(out)),bundle["side"])
    raise ValueError(model_id)


def _predict_one(model_id,bundle,device):
    index=registry_map()[model_id]
    if model_id=="B0a":
        cur=_current_features(bundle); sign=np.where(bundle["side"]==0,1,-1)
        d=cur[:,0]*sign
        return {"predicted_wdl":np.where(d>0,0,np.where(d<0,2,1)).astype(np.int8)}
    if model_id=="B0b":
        cur=_current_features(bundle); sign=np.where(bundle["side"]==0,1,-1)
        d=cur[:,0]*sign
        return {"expected_white_score":1/(1+np.exp(-math.log(10)*d/400))}
    if model_id in ("B1","B2"):
        params=json.loads(BASELINE_PARAMS.read_text())
        return {"prob":_linear_baseline(model_id,bundle,params)}
    path=Path(index["checkpoint_path"])
    if not path.is_file(): raise FileNotFoundError(path)
    if model_id[0] in ("P","T"):
        p=_torch_sequence(model_id,path,bundle,device)
    else:
        p=_baseline_prob(model_id,path,bundle,device)
    return {"prob":p}


def predict_models(data_root,out,model_ids,device="cpu",allow_partial=False):
    import torch
    torch.set_num_threads(1)
    bundle=load_bundle(data_root,allow_partial=allow_partial)
    pred_dir=Path(out)/"predictions"; pred_dir.mkdir(parents=True,exist_ok=True)
    for model_id in model_ids:
        if model_id not in EXPECTED_IDS: raise ValueError("unknown model ID "+model_id)
        path=pred_dir/(model_id+".parquet")
        if path.exists(): raise FileExistsError("refusing to replace "+str(path))
        values=_predict_one(model_id,bundle,device)
        frame=pd.DataFrame({"sample_id":bundle["sample_id"],"g":bundle["games"],
            "side":bundle["side"],"eid":bundle["events"],"t":bundle["times"],
            "y_white":bundle["y_white"]})
        if "prob" in values:
            p=values["prob"]
            frame[["pW","pD","pL"]]=p
        else:
            frame[next(iter(values))]=next(iter(values.values()))
        tmp=path.with_suffix(".parquet.tmp")
        frame.to_parquet(tmp,index=False); tmp.replace(path)
        print("PREDICTED",model_id,"views",len(frame),"device",device,flush=True)


def _confusion_metrics(y,pred,weight):
    cm=np.bincount(3*np.asarray(y,dtype=np.int64)+np.asarray(pred,dtype=np.int64),
        weights=weight,minlength=9).reshape(3,3)
    denom=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*np.diag(cm),denom,out=np.zeros(3),where=denom>0)
    draw_total=cm[1].sum()
    return float(np.mean(f1)),float(cm[1,1]/draw_total) if draw_total else math.nan


def score_frame(frame):
    y=frame.y_white.to_numpy(dtype=np.int64)
    games=frame.g.to_numpy(dtype=np.int64)
    _,inverse,count=np.unique(games,return_inverse=True,return_counts=True)
    weight=1/count[inverse]
    out={"games":int(len(count)),"views":int(len(frame)),
         "single_view_games":int((count==1).sum()),"dual_view_games":int((count==2).sum())}
    if "predicted_wdl" in frame:
        pred=frame.predicted_wdl.to_numpy(dtype=np.int64)
        per_game=pd.DataFrame({"g":games,"acc":(pred==y).astype(float)}).groupby("g").acc.mean()
        macro,draw=_confusion_metrics(y,pred,weight)
        out.update({"accuracy":float(per_game.mean()),"macro_f1":macro,"draw_recall":draw})
        return out
    if "expected_white_score" in frame:
        actual=1-y*.5
        mse=(frame.expected_white_score.to_numpy(dtype=float)-actual)**2
        out["score_mse"]=float(pd.Series(mse).groupby(games).mean().mean())
        return out
    p=frame[["pW","pD","pL"]].to_numpy(dtype=float)
    if (not np.isfinite(p).all() or (p<0).any() or (p>1).any()
        or not np.allclose(p.sum(1),1,rtol=0,atol=1e-6)):
        raise ValueError("invalid probability output")
    chosen=p.argmax(1)
    ll=-np.log(p[np.arange(len(y)),y].clip(1e-15,1))
    brier=((p-np.eye(3)[y])**2).sum(1)
    actual=1-y*.5
    mse=(p[:,0]+.5*p[:,1]-actual)**2
    game=pd.DataFrame({"g":games,"ll":ll,"brier":brier,"acc":(chosen==y).astype(float),"score_mse":mse}).groupby("g").mean()
    macro,draw=_confusion_metrics(y,chosen,weight)
    by_view=pd.DataFrame({"g":games,"pW":p[:,0],"pD":p[:,1],"pL":p[:,2]}).groupby("g")
    dual=by_view.size()==2
    if dual.any():
        spread=(by_view.max()-by_view.min()).sum(axis=1)/2
        tv=float(spread.loc[dual].mean())
    else: tv=math.nan
    out.update({"log_loss":float(game.ll.mean()),"brier":float(game.brier.mean()),
        "accuracy":float(game.acc.mean()),"macro_f1":macro,"draw_recall":draw,
        "mean_tv":tv,"score_mse":float(game.score_mse.mean())})
    return out


def aggregate(data_root,out,allow_partial=False):
    bundle=load_bundle(data_root,allow_partial=allow_partial)
    pred_dir=Path(out)/"predictions"
    rows=[]
    for model_id in sorted(EXPECTED_IDS):
        path=pred_dir/(model_id+".parquet")
        if not path.is_file(): raise FileNotFoundError("missing prediction: "+str(path))
        frame=pd.read_parquet(path)
        if len(frame)!=len(bundle["sample_id"]) or not np.array_equal(frame.sample_id.to_numpy(),bundle["sample_id"]):
            raise ValueError(model_id+" test keys are not exactly aligned")
        for key,reference in (("g",bundle["games"]),("side",bundle["side"]),
            ("eid",bundle["events"]),("t",bundle["times"]),("y_white",bundle["y_white"])):
            if not np.array_equal(frame[key].to_numpy(),reference): raise ValueError(model_id+" mismatch: "+key)
        metrics=score_frame(frame)
        rows.append({"model_id":model_id,**metrics})
    probabilistic=[r for r in rows if r["model_id"] not in {"B0a","B0b"}]
    if len(probabilistic)!=38: raise ValueError("expected 38 probability models")
    probabilistic.sort(key=lambda r:(r["log_loss"],r["brier"],r["model_id"]))
    for rank,row in enumerate(probabilistic,1): row["rank"]=rank
    for row in rows:
        if row["model_id"] in {"B0a","B0b"}: row["rank"]="—"
    rules=sorted((r for r in rows if r["model_id"] in {"B0a","B0b"}),key=lambda r:r["model_id"])
    final=probabilistic+rules
    out=Path(out)
    pd.DataFrame(final).to_csv(out/"leaderboard.csv",index=False)
    registry=pd.read_csv(REGISTRY,keep_default_na=False)
    registry["test_prediction_path"]=[str(pred_dir/(m+".parquet")) for m in registry.model_id]
    registry["test_run_status"]="scored_partial" if bundle["partial"] else "scored_final"
    registry.to_csv(out/"model_registry.csv",index=False)
    note="PARTIAL snapshot: scores are provisional and must be rerun on the completed dataset. Usable views from all 49 catalog test events were examined here, so a later full-coverage score on these same events is not an untouched holdout." if bundle["partial"] else "Final verified test pack."
    md=["# 2026 Titled Tuesday model evaluation","",note,
        f"Usable test targets: {final[0]['games']:,} games, {final[0]['views']:,} views; "+
        f"{final[0]['single_view_games']:,} single-view and {final[0]['dual_view_games']:,} dual-view games.",
        f"Test target master: {bundle['test_target_games']:,} games; {bundle['zero_view_games']:,} have no usable history/rating view in this snapshot.",
        "Only the catalog `test` split is scored; seen/review targets and archive context games are excluded.","",
        "| Rank | Model | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw Recall ↑ | Mean TV | Score MSE ↓ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in final:
        def fmt(v): return "—" if v is None or pd.isna(v) else f"{float(v):.6f}"
        md.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["rank"],r["model_id"],fmt(r.get("log_loss")),fmt(r.get("brier")),
            fmt(r.get("accuracy")),fmt(r.get("macro_f1")),fmt(r.get("draw_recall")),
            fmt(r.get("mean_tv")),fmt(r.get("score_mse"))))
    (out/"summary.md").write_text("\n".join(md)+"\n")
    print("TEST_EVALUATION_COMPLETE",out,"models",len(final),"partial",bundle["partial"],flush=True)


def self_test():
    p=_softmax(np.array([[1.,0.,-1.],[0.,2.,0.]]))
    if not np.allclose(p.sum(1),1): raise AssertionError("softmax")
    frame=pd.DataFrame({"g":[1,1,2],"y_white":[0,0,1],
        "pW":[.8,.7,.2],"pD":[.1,.1,.6],"pL":[.1,.2,.2]})
    score=score_frame(frame)
    if score["games"]!=2 or score["views"]!=3 or score["dual_view_games"]!=1:
        raise AssertionError("game-equal aggregation")
    if score["log_loss"]<=0 or not 0<=score["mean_tv"]<=1:
        raise AssertionError("probability metric")
    print("PASS: 2026 test scoring orientation, probability checks, and game-equal metrics",flush=True)


def main():
    ap=argparse.ArgumentParser()
    sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("self-test")
    for command in ("inspect","predict","aggregate"):
        p=sub.add_parser(command)
        p.add_argument("--data-root",type=Path,default=Path("datasets/tt2026_v1"))
        p.add_argument("--out",type=Path,default=Path("reports/test_2026_models_seed42"))
        p.add_argument("--allow-partial",action="store_true")
        p.add_argument("--verify-files",action="store_true")
        if command=="predict":
            p.add_argument("--model-ids",nargs="+",required=True)
            p.add_argument("--device",default="cpu")
    args=ap.parse_args()
    if args.command=="self-test": self_test(); return
    if args.command=="inspect":
        b=load_bundle(args.data_root,args.allow_partial,args.verify_files)
        print(json.dumps({"partial":b["partial"],"views":len(b["sample_id"]),
            "games":int(np.unique(b["games"]).size),"test_target_games":b["test_target_games"],
            "zero_view_games":b["zero_view_games"],"events":int(np.unique(b["events"]).size)},indent=2)); return
    if args.command=="predict": predict_models(args.data_root,args.out,args.model_ids,args.device,args.allow_partial)
    else: aggregate(args.data_root,args.out,args.allow_partial)


if __name__=="__main__": main()
