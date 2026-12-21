"""Fit B4-B7 on the unchanged T0U development views and score full TT validation."""
import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_processing.pack import readbin
from evaluation.score import score as write_score
from train_baseline.data import OUT as FEATURE_ROOT,VALID as VALID_PATH
from train_transformer.T_P_model.fit import BatchSampler

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/"runs"/"baselines_seed42"
MODEL_CONFIG_DIR=ROOT/"train_baseline/configs"
TRAIN_VIEWS=5078912
VALID_VIEWS=8993
VALID_GAMES=7724
SEED=42


class B7MLP(nn.Module):
    def __init__(self,hidden=(384,384),dropout=0.1):
        super().__init__()
        h1,h2=map(int,hidden)
        self.net=nn.Sequential(
            nn.Linear(4,h1),nn.GELU(),nn.Dropout(float(dropout)),
            nn.Linear(h1,h2),nn.GELU(),nn.Dropout(float(dropout)),
            nn.Linear(h2,3))
    def forward(self,x): return self.net(x)


def _load_cache():
    manifest=json.loads((FEATURE_ROOT/"feature_manifest.json").read_text())
    if manifest.get("train_views")!=TRAIN_VIEWS or manifest.get("validation_views")!=VALID_VIEWS:
        raise ValueError("four-feature cache has unexpected sample counts")
    arrays={k:np.load(FEATURE_ROOT/(name+".npy"),mmap_mode="r") for k,name in {
        "train_x":"train_X","train_y":"train_y","valid_x":"valid_X",
        "valid_y":"valid_y","valid_w":"valid_weight"}.items()}
    if arrays["train_x"].shape!=(TRAIN_VIEWS,4) or arrays["valid_x"].shape!=(VALID_VIEWS,4):
        raise ValueError("bad four-feature matrix shape")
    return arrays,manifest


def _score_output_dir(model_id):
    return RUNS/model_id/"validation_scores"


def _archive_partial(path):
    path=Path(path)
    if path.exists():
        from datetime import datetime,timezone
        name=path.name+".incomplete."+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path.rename(path.with_name(name))


def _write_training_progress(out,data):
    path=out/"progress.json"
    temp=path.with_name(path.name+".tmp")
    temp.write_text(json.dumps(data,indent=2,default=str)+"\n")
    os.replace(temp,path)


def _probability_order(classes,prob):
    classes=np.asarray(classes)
    wanted=np.array([0,1,2])
    if set(map(int,classes.tolist()))!=set(wanted.tolist()):
        raise ValueError(f"classifier classes are not W/D/L IDs 0,1,2: {classes}")
    order=[int(np.flatnonzero(classes==label)[0]) for label in wanted]
    result=np.asarray(prob,dtype=np.float64)[:,order]
    if (not np.isfinite(result).all() or (result<0).any() or (result>1).any()
        or not np.allclose(result.sum(axis=1),1,atol=1e-6,rtol=0)):
        raise ValueError("bad three-class probability output")
    return result


def _complete(model_id,config_sha256):
    out=RUNS/model_id
    try:
        meta=json.loads((out/"meta.json").read_text())
        done=json.loads((out/"training_complete.json").read_text())
        summary=json.loads((_score_output_dir(model_id)/"summary.json").read_text())
        return (done.get("status")=="complete" and done.get("model_id")==model_id
            and meta.get("model_config_sha256")==config_sha256
            and meta.get("seed")==SEED and summary.get("views")==VALID_VIEWS
            and summary.get("games")==VALID_GAMES)
    except (OSError,ValueError):
        return False


def _load_model_config(model_id):
    path=MODEL_CONFIG_DIR/f"{model_id}.json"
    config=json.loads(path.read_text())
    if config.get("model_id")!=model_id or config.get("seed")!=SEED:
        raise ValueError("baseline per-model config ID/seed mismatch: "+str(path))
    return path,config["model"]


def _probabilities(model_id,model,X,device,scaler=None):
    if model_id=="B7":
        mu=np.asarray(scaler["mu"],dtype=np.float32); sd=np.asarray(scaler["sd"],dtype=np.float32)
        model.eval(); chunks=[]
        with torch.no_grad():
            for i in range(0,len(X),1024):
                x=(np.asarray(X[i:i+1024],dtype=np.float32)-mu)/sd
                chunks.append(torch.softmax(model(torch.from_numpy(x).to(device)),dim=1).cpu().numpy())
        p=np.concatenate(chunks)
        return _probability_order(np.arange(3),p)
    return None


def _write_score(model_id,prob,out):
    if prob is None: raise ValueError(f"missing probabilities for {model_id}")
    valid=readbin("datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin")
    score_dir=out/"validation_scores"
    _archive_partial(score_dir)
    write_score(valid,prob,score_dir)
    summary=json.loads((score_dir/"summary.json").read_text())
    if summary.get("games")!=VALID_GAMES or summary.get("views")!=VALID_VIEWS:
        raise ValueError(f"{model_id} did not score the full validation set")
    return summary


def fit_model(model_id,device="cpu"):
    if model_id not in ("B4","B5","B6","B7"): raise ValueError(model_id)
    model_config_path,spec=_load_model_config(model_id)
    config_sha256=hashlib.sha256(model_config_path.read_bytes()).hexdigest()
    arrays,manifest=_load_cache()
    X=arrays["train_x"]; y=arrays["train_y"]
    V=arrays["valid_x"]; vy=arrays["valid_y"]; vw=arrays["valid_w"]
    out=RUNS/model_id; out.mkdir(parents=True,exist_ok=True)
    if _complete(model_id,config_sha256):
        print(model_id,"already complete; skipping",flush=True)
        return
    base_meta={"model_id":model_id,"seed":SEED,"train_path":"datasets/blitz_wdl_v2/development/train/train.bin",
        "validation_path":"datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin",
        "train_rating_proxy":"mixed_rating_proxy_v1",
        "validation_rating_proxy":"lagged_both_v1",
        "model_config_sha256":config_sha256,"model_config":spec,
        "train_sha256":manifest["train_sha256"],"valid_sha256":manifest["valid_sha256"],
        "train_views":TRAIN_VIEWS,"validation_views":VALID_VIEWS,
        "features":["diff","mean","base","inc"],"train_view_weights":"uniform",
        "validation_view_weight":"inverse views per game","device":device}
    if (out/"meta.json").exists():
        old=json.loads((out/"meta.json").read_text())
        if any(old.get(k)!=v for k,v in base_meta.items()):
            raise ValueError(f"{model_id} output has a different data/config")
    else:
        (out/"meta.json").write_text(json.dumps(base_meta,indent=2)+"\n")
    print("START",model_id,"device",device,flush=True)
    if model_id=="B4":
        from sklearn import __version__ as sklearn_version
        from sklearn.ensemble import RandomForestClassifier
        from joblib import dump,load
        model_path=out/"model.joblib"
        model=load(model_path) if model_path.exists() else RandomForestClassifier(
            n_estimators=min(int(spec["tree_chunk_size"]),int(spec["n_estimators"])),
            max_depth=int(spec["max_depth"]),min_samples_leaf=int(spec["min_samples_leaf"]),
            max_features=float(spec["max_features"]),criterion=spec["criterion"],
            bootstrap=bool(spec["bootstrap"]),random_state=SEED,n_jobs=int(spec["n_jobs"]),warm_start=True)
        while model.n_estimators<int(spec["n_estimators"]):
            model.set_params(n_estimators=min(int(spec["n_estimators"]),model.n_estimators+int(spec["tree_chunk_size"])))
            model.fit(X,y)
            temp=out/"model.partial.joblib"; dump(model,temp,compress=0); os.replace(temp,model_path)
            (out/"progress.json").write_text(json.dumps({"trees":model.n_estimators},indent=2)+"\n")
            print("B4 trees",model.n_estimators,flush=True)
        prob=_probability_order(model.classes_,model.predict_proba(V))
        meta={**base_meta,"library_version":sklearn_version,
              "params":model.get_params(),"trees":model.n_estimators,
              "max_depth":int(spec["max_depth"]),"criterion":spec["criterion"],
              "min_samples_leaf":int(spec["min_samples_leaf"])}
    elif model_id=="B5":
        import catboost
        from catboost import CatBoostClassifier,Pool
        if device!="cuda:0": raise ValueError("B5 must run on its assigned V100")
        model_path=out/"model.cbm"
        if model_path.exists():
            model=CatBoostClassifier(); model.load_model(str(model_path),format="cbm")
        else:
            model=CatBoostClassifier(loss_function=spec["loss_function"],eval_metric=spec["eval_metric"],
                iterations=int(spec["iterations"]),depth=int(spec["depth"]),
                learning_rate=float(spec["learning_rate"]),l2_leaf_reg=float(spec["l2_leaf_reg"]),random_seed=SEED,
                task_type=spec["task_type"],devices="0",thread_count=int(spec["thread_count"]),verbose=50,allow_writing_files=True,
                train_dir=str(out/"catboost_info"),save_snapshot=True,
                snapshot_file=str(out/"catboost.snapshot"),snapshot_interval=60)
            train_pool=Pool(X,label=y)
            valid_pool=Pool(V,label=vy,weight=vw)
            model.fit(train_pool,eval_set=valid_pool,early_stopping_rounds=int(spec["early_stopping_rounds"]),use_best_model=True,verbose=50)
            temp=out/"model.partial.cbm"; model.save_model(str(temp),format="cbm"); os.replace(temp,model_path)
        prob=_probability_order(model.classes_,model.predict_proba(V))
        meta={**base_meta,"library_version":catboost.__version__,"model_config":spec,
              "iterations":int(spec["iterations"]),"depth":int(spec["depth"]),
              "learning_rate":float(spec["learning_rate"]),"l2_leaf_reg":float(spec["l2_leaf_reg"]),
              "best_iteration":int(model.get_best_iteration()),
              "best_validation_multiclass":model.get_best_score().get("validation",{}).get("MultiClass"),
              "method":"CatBoost four-feature WDL adaptation; hyperparameters fixed by project"}
    elif model_id=="B6":
        import xgboost
        from xgboost import XGBClassifier
        if device!="cuda:0": raise ValueError("B6 must run on its assigned V100")
        model=XGBClassifier(objective=spec["objective"],num_class=int(spec["num_class"]),
            n_estimators=int(spec["n_estimators"]),max_depth=int(spec["max_depth"]),
            learning_rate=float(spec["learning_rate"]),subsample=float(spec["subsample"]),
            colsample_bytree=float(spec["colsample_bytree"]),reg_lambda=float(spec["reg_lambda"]),
            tree_method=spec["tree_method"],device="cuda",eval_metric=spec["eval_metric"],
            early_stopping_rounds=int(spec["early_stopping_rounds"]),
            random_state=SEED,n_jobs=int(spec["n_jobs"]),verbosity=1)
        model_path=out/"model.ubj"
        if model_path.exists():
            booster=xgboost.Booster()
            booster.load_model(str(model_path))
            best_iteration=int(booster.attr("best_iteration"))
        else:
            model.fit(X,y,eval_set=[(V,vy)],sample_weight_eval_set=[vw],verbose=50)
            booster=model.get_booster()
            best_iteration=int(model.best_iteration)
            temp=out/"model.partial.ubj"
            temp.unlink(missing_ok=True)
            booster.save_model(str(temp)); os.replace(temp,model_path)
        prob=_probability_order(np.arange(3),booster.predict(
            xgboost.DMatrix(V),iteration_range=(0,best_iteration+1)))
        nll=-np.log(prob[np.arange(len(prob)),np.asarray(vy,dtype=np.int64)].clip(1e-15,1))
        best_validation=float(np.dot(nll,np.asarray(vw,dtype=np.float64))/np.sum(vw))
        meta={**base_meta,"library_version":xgboost.__version__,"model_config":spec,
            "objective":spec["objective"],"num_class":int(spec["num_class"]),
            "n_estimators":int(spec["n_estimators"]),"max_depth":int(spec["max_depth"]),
            "learning_rate":float(spec["learning_rate"]),"subsample":float(spec["subsample"]),
            "colsample_bytree":float(spec["colsample_bytree"]),"reg_lambda":float(spec["reg_lambda"]),
            "best_iteration":best_iteration,
            "best_validation_mlogloss":best_validation}
    else:
        scaler=manifest["b7_standardization"]
        hidden=tuple(map(int,spec["hidden"]))
        model_meta={**base_meta,"architecture":"4-"+"-".join(map(str,hidden))+"-3",
            "activation":spec["activation"],"dropout":float(spec["dropout"]),"params":150915,"scaler":scaler,
            "optimizer":spec["optimizer"],"learning_rate":float(spec["learning_rate"]),
            "weight_decay":float(spec["weight_decay"]),"batch":int(spec["batch"]),
            "epochs":int(spec["max_epochs"]),"seed":SEED,"library_version":torch.__version__,"model_config":spec}
        if not _complete("B7",config_sha256):
            model,model_meta=_fit_b7(X,y,V,vy,vw,out,model_meta,scaler,device,spec)
        checkpoint=torch.load(out/"model.pt",map_location=device,weights_only=True)
        model=B7MLP(hidden, float(spec["dropout"])).to(device); model.load_state_dict(checkpoint["model"]); model.eval()
        prob=_probabilities("B7",model,V,device,scaler)
        meta=model_meta
    if model_id!="B7":
        (out/"meta.json").write_text(json.dumps(meta,indent=2,default=str)+"\n")
    summary=_write_score(model_id,prob,out)
    (out/"training_complete.json").write_text(json.dumps({"status":"complete","model_id":model_id,
        "games":summary["games"],"views":summary["views"],"completed_at":__import__("datetime").datetime.now().astimezone().isoformat()},indent=2)+"\n")
    print("COMPLETE",model_id,summary["game_mean"],flush=True)


def self_test(device="cpu"):
    from sklearn.ensemble import RandomForestClassifier
    from catboost import CatBoostClassifier,Pool
    from xgboost import XGBClassifier
    import xgboost as xgb_lib
    from train_baseline.data import extract_current_features
    from data_processing.pack import ROW
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("baseline self-test requires a V100-visible CUDA device")
    rng=np.random.default_rng(SEED)
    rows=np.zeros(120,dtype=ROW)
    rows["g"]=np.arange(120)+1000; rows["y"]=np.arange(120)%3
    rows["x"][:,:15,:]=rng.normal(size=(120,15,7)).astype(np.float32)
    rows["x"][:,15,0]=rng.normal(size=120)
    rows["x"][:,15,1]=rng.uniform(1000,2500,size=120)
    rows["x"][:,15,5]=300; rows["x"][:,15,6]=1
    rows["x"][:,15,2:5]=0
    base=extract_current_features(rows)
    changed=rows.copy(); changed["x"][:,:15,:]=rng.normal(size=(120,15,7))*1000
    if not np.array_equal(base,extract_current_features(changed)):
        raise AssertionError("history changed the B4-B7 feature matrix")
    mlp=B7MLP().eval()
    if sum(p.numel() for p in mlp.parameters())!=150915:
        raise AssertionError("B7 parameter count mismatch")
    with torch.no_grad():
        before=mlp(torch.from_numpy(base)).numpy()
        after=mlp(torch.from_numpy(extract_current_features(changed))).numpy()
    if not np.array_equal(before,after): raise AssertionError("history changed B7 prediction")
    X=rng.normal(size=(240,4)).astype(np.float32); y=np.arange(240)%3
    rf=RandomForestClassifier(n_estimators=3,max_depth=12,min_samples_leaf=20,
        max_features=1.0,criterion="log_loss",bootstrap=True,random_state=SEED,n_jobs=2)
    rf.fit(X,y); _probability_order(rf.classes_,rf.predict_proba(X[:8]))
    val_w=np.linspace(.5,1.5,60,dtype=np.float32)
    cat=CatBoostClassifier(loss_function="MultiClass",iterations=5,depth=2,
        learning_rate=0.05,l2_leaf_reg=5,random_seed=SEED,task_type="GPU",devices="0",
        verbose=False,allow_writing_files=False)
    cat.fit(Pool(X[:180],label=y[:180]),
        eval_set=Pool(X[180:],label=y[180:],weight=val_w),
        early_stopping_rounds=2,use_best_model=True,verbose=False)
    _probability_order(cat.classes_,cat.predict_proba(X[:8]))
    xgb=XGBClassifier(objective="multi:softprob",num_class=3,n_estimators=2,
        max_depth=2,learning_rate=0.05,subsample=0.8,colsample_bytree=1.0,
        reg_lambda=5,tree_method="hist",device="cuda",eval_metric="mlogloss",
        early_stopping_rounds=1,random_state=SEED,n_jobs=2,verbosity=0)
    xgb.fit(X[:180],y[:180],eval_set=[(X[180:],y[180:])],
        sample_weight_eval_set=[val_w],verbose=False)
    fitted=_probability_order(xgb.classes_,xgb.predict_proba(X[:8]))
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temp_dir:
        path=Path(temp_dir)/"smoke.ubj"
        xgb.get_booster().save_model(str(path))
        booster=xgb_lib.Booster(); booster.load_model(str(path))
        resumed=_probability_order(np.arange(3),booster.predict(
            xgb_lib.DMatrix(X[:8]),iteration_range=(0,int(xgb.best_iteration)+1)))
    if not np.allclose(fitted,resumed,atol=1e-7,rtol=0):
        raise AssertionError("B6 native Booster save/load changed probabilities")
    print("PASS: four-feature target-only matrix, B7 shape, B4-B6 class order and GPU smoke fit",flush=True)


def _fit_b7(X,y,V,vy,vw,out,meta,scaler,device,spec):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); torch.manual_seed(SEED)
    mu=np.asarray(scaler["mu"],dtype=np.float32); sd=np.asarray(scaler["sd"],dtype=np.float32)
    model=B7MLP(tuple(map(int,spec["hidden"])),float(spec["dropout"])).to(device)
    if sum(p.numel() for p in model.parameters())!=150915: raise ValueError("B7 parameter count mismatch")
    opt=torch.optim.AdamW(model.parameters(),lr=float(spec["learning_rate"]),
        weight_decay=float(spec["weight_decay"]),foreach=False)
    batch=int(spec["batch"]); epochs=int(spec["max_epochs"])
    train_bin=readbin("datasets/blitz_wdl_v2/development/train/train.bin")
    high=int((train_bin["r"]>=2300).sum())
    check=math.ceil(high/batch); patience=int(spec["patience_epochs"])*math.ceil(len(y)/batch)
    stream=BatchSampler(np.arange(len(y),dtype=np.int64),batch,SEED)
    steps=epochs*math.ceil(len(y)/batch)
    best=float("inf"); picked=0; best_step=0; start_step=0; start=0; acc=0.
    latest=out/"latest.pt"; best_path=out/"model.pt"; log_path=out/"log.jsonl"
    if latest.exists():
        s=torch.load(latest,map_location="cpu",weights_only=False)
        if s.get("meta")!=meta: raise ValueError("B7 resume meta mismatch")
        model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"])
        stream.load_state_dict(s["sampler"]); start_step=int(s["step"])
        best=float(s["best"]); picked=int(s["picked"]); best_step=int(s["best_step"])
        start=int(s.get("start",start_step)); acc=float(s.get("acc",0.))
        torch.set_rng_state(s["torch_rng"]); torch.cuda.set_rng_state(s["cuda_rng"],device)
        row=s.get("row")
        if row is not None:
            logged=log_path.read_text().splitlines() if log_path.exists() else []
            if not logged or int(json.loads(logged[-1])["step"])<int(row["step"]):
                with log_path.open("a") as f: f.write(json.dumps(row)+"\n")
        if row is not None and best_step==start_step:
            temp=out/"model.partial.pt"; torch.save({"model":model.state_dict(),"meta":meta,"record":row},temp)
            os.replace(temp,best_path); (out/"choice.json").write_text(json.dumps(row)+"\n")
    Vn=((np.asarray(V,dtype=np.float32)-mu)/sd)
    Vt=torch.from_numpy(Vn).to(device); yt=np.asarray(vy,dtype=np.int64); wt=np.asarray(vw,dtype=np.float64)
    last=start_step; first=steps+1 if start_step and start_step-picked>=patience else start_step+1
    for step in range(first,steps+1):
        ix=next(stream); xb=(np.asarray(X[ix],dtype=np.float32)-mu)/sd
        x=torch.from_numpy(xb).to(device); target=torch.as_tensor(np.asarray(y[ix],dtype=np.int64),device=device)
        model.train(); opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(x),target)
        loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True); opt.step()
        acc+=float(loss.item())
        if step%check and step!=steps: continue
        model.eval()
        with torch.no_grad():
            logits=torch.cat([model(Vt[i:i+1024]) for i in range(0,len(Vt),1024)],0)
            probs=torch.softmax(logits,dim=1).cpu().numpy()
        nll=-np.log(probs[np.arange(len(probs)),yt].clip(1e-15,1))
        score=float(np.dot(nll,wt)/wt.sum())
        row={"step":step,"train_loss":acc/(step-start),"valid_ll":score,"passes":step*batch/len(y)}
        acc=0.; start=step; improved=score<best-1e-6
        if improved: best=score; picked=step; best_step=step
        state={"model":model.state_dict(),"optimizer":opt.state_dict(),"sampler":stream.state_dict(),
            "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state(device).cpu(),
            "meta":meta,"step":step,"best":best,"picked":picked,"best_step":best_step,
            "start":start,"acc":acc,"row":row}
        tmp=out/"latest.partial.pt"; torch.save(state,tmp); os.replace(tmp,latest)
        if improved:
            tmp=out/"model.partial.pt"; torch.save({"model":model.state_dict(),"meta":meta,"record":row},tmp)
            os.replace(tmp,best_path); (out/"choice.json").write_text(json.dumps(row)+"\n")
        with log_path.open("a") as f: f.write(json.dumps(row)+"\n")
        last=step
        if step-picked>=patience: break
    meta={**meta,"best_iteration":best_step,"best_validation_log_loss":best,
        "check_interval":check,"max_epochs":epochs}
    temp=out/"meta.json.tmp"; temp.write_text(json.dumps(meta,indent=2)+"\n"); os.replace(temp,out/"meta.json")
    if not best_path.is_file(): raise RuntimeError("B7 best checkpoint missing")
    if not (out/"training_complete.json").exists():
        (out/"training_complete.json").write_text(json.dumps({"status":"trained","last_step":last},indent=2)+"\n")
    return model,meta


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("fit","self-test"))
    parser.add_argument("model_id",nargs="?",choices=("B4","B5","B6","B7"))
    parser.add_argument("--device",default="cpu")
    args=parser.parse_args()
    if args.command=="self-test": self_test(args.device); return
    if not args.model_id: parser.error("fit requires B4, B5, B6, or B7")
    fit_model(args.model_id,args.device)


if __name__=="__main__": main()
