#!/usr/bin/env python3
"""Decompose 2025 TT WDL Log Loss into draw and conditional-winner components."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.pack import readbin

SEED=42
GAMES=7724
VIEWS=8993
SINGLE=6455
DUAL=1269
HISTORIES=(15,10,5,0)
WEIGHTS=("U","L","E","C")
GRID_IDS=[f"{s}{h}{w}" for s in ("T","P") for h in HISTORIES for w in WEIGHTS]
EPS=1e-15


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def loss_parts(prob,y_white):
    p=np.asarray(prob,dtype=np.float64)
    y=np.asarray(y_white,dtype=np.int64)
    draw=np.clip(p[:,1],EPS,1-EPS)
    decisive_prob=np.maximum(p[:,0]+p[:,2],EPS)
    r=np.clip(p[:,0]/decisive_prob,EPS,1-EPS)
    is_draw=y==1
    draw_loss=np.where(is_draw,-np.log(draw),-np.log1p(-draw))
    winner_loss=np.where(y==0,-np.log(r),np.where(y==2,-np.log1p(-r),0.0))
    total=draw_loss+winner_loss
    class_loss=-np.log(np.clip(p[np.arange(len(y)),y],EPS,1.0))
    if not np.allclose(total,class_loss,atol=1e-10,rtol=1e-10):
        raise ValueError("draw/winner decomposition does not equal WDL Log Loss")
    draw_brier=np.square(p[:,1]-is_draw.astype(np.float64))
    return {"total":total,"draw":draw_loss,"winner":winner_loss,
            "draw_brier":draw_brier,"p_draw":p[:,1],"conditional_white":r}


def _game_mean(values, inverse, counts, n_games):
    values=np.asarray(values,dtype=np.float64)
    return np.bincount(inverse,weights=values/counts[inverse],minlength=n_games)


def _write_csv(path,rows,fields=None):
    path=Path(path)
    if fields is None: fields=list(rows[0]) if rows else []
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_validation(path):
    data=readbin(path)
    if len(data)!=VIEWS or len(np.unique(data["g"]))!=GAMES:
        raise ValueError("validation pack must contain 7,724 games and 8,993 views")
    side=data["side"].astype(np.int64)
    y=np.where(side==0,data["y"],2-data["y"]).astype(np.int64)
    q=data["x"][:,15,:]
    if q[:,2:5].any(): raise ValueError("current target result is not zero-masked")
    rows=pd.DataFrame({"g":data["g"].astype(np.int64),"side":side,
        "eid":data["eid"].astype(np.int64),"t":data["t"].astype(np.int64),
        "y_white":y,"diff":np.where(side==0,q[:,0],-q[:,0]).astype(np.float64),
        "mean":q[:,1].astype(np.float64),"base":q[:,5].astype(np.float64),
        "inc":q[:,6].astype(np.float64)})
    rows=rows.sort_values(["g","side"]).reset_index(drop=True)
    if rows.duplicated(["g","side"]).any(): raise ValueError("duplicate validation key")
    return data,rows


def resolve_prediction_paths(root,grid,manifest_path=None):
    ids=GRID_IDS if grid else ["T0L","T15L"]
    registry_path=Path(root)/"reports/ablation_seed42/model_registry.csv"
    registry=pd.read_csv(registry_path,keep_default_na=False)
    if registry.model_id.duplicated().any(): raise ValueError("duplicate model ID in model registry")
    table=registry.set_index("model_id")
    if grid and set(GRID_IDS)-set(table.index):
        raise ValueError("model registry is missing P/T ablation IDs")
    paths={model:Path(root)/str(table.loc[model,"validation_score_path"])/"views.parquet"
           for model in ids}
    if manifest_path:
        m=pd.read_csv(manifest_path,keep_default_na=False)
        if not {"model_id","path"}.issubset(m.columns) or m.model_id.duplicated().any():
            raise ValueError("manifest must have unique model_id,path columns")
        allowed=set(ids)
        for row in m.itertuples(index=False):
            if row.model_id not in allowed: raise ValueError(f"manifest model not requested: {row.model_id}")
            p=Path(row.path); paths[row.model_id]=p if p.is_absolute() else Path(root)/p
    missing=[model for model,path in paths.items() if not path.is_file()]
    if missing: raise FileNotFoundError("missing full-validation predictions: "+", ".join(missing))
    return paths


def align_prediction(model_id,path,expected):
    if Path(path).suffix.lower()==".parquet":
        pred=pd.read_parquet(path)
    else:
        pred=pd.read_csv(path)
    required={"g","side","eid","t","y_white","pW","pD","pL"}
    if not required.issubset(pred.columns):
        raise ValueError(f"{model_id}: missing prediction columns {sorted(required-set(pred.columns))}")
    if pred.duplicated(["g","side"]).any() or len(pred)!=len(expected):
        raise ValueError(f"{model_id}: duplicate key or prediction count mismatch")
    aligned=pred.set_index(["g","side"]).reindex(pd.MultiIndex.from_frame(expected[["g","side"]]))
    aligned=aligned.reset_index()
    for col in ("eid","t","y_white"):
        if not np.array_equal(aligned[col].to_numpy(),expected[col].to_numpy()):
            raise ValueError(f"{model_id}: validation {col} mismatch")
    p=aligned[["pW","pD","pL"]].to_numpy(dtype=np.float64)
    if (not np.isfinite(p).all() or (p<0).any() or (p>1).any()
        or not np.allclose(p.sum(axis=1),1,atol=1e-6,rtol=0)):
        raise ValueError(f"{model_id}: invalid probability row")
    return aligned,p


def _game_data(expected):
    first=expected.groupby("g",sort=True).first()
    counts=expected.groupby("g",sort=True).size().astype(int)
    games=first[["eid","t","y_white","diff","mean","base","inc"]].copy()
    games["views"]=counts
    games["utc_date"]=pd.to_datetime(games["t"],unit="s",utc=True).dt.strftime("%Y-%m-%d")
    games["gap"] = pd.cut(games["diff"].abs(),[0,50,100,200,np.inf],right=False,
                          labels=["0-49","50-99","100-199","200+"])
    return games


def _model_game_losses(prob,expected,games):
    parts=loss_parts(prob,expected["y_white"].to_numpy())
    ids=np.sort(expected["g"].unique())
    _,inverse,counts=np.unique(expected["g"].to_numpy(),return_inverse=True,return_counts=True)
    out=games.copy()
    for name,values in parts.items():
        out[name]=_game_mean(values,inverse,counts,len(ids))
    out["actual_draw"]=out["y_white"].eq(1)
    return out,parts


def _metric_row(model,game,views,parts):
    g=game
    draw_mask=g["actual_draw"].to_numpy()
    decis_mask=~draw_mask
    count=len(g)
    def mean(field,mask=None):
        a=g[field].to_numpy(dtype=np.float64)
        return float(a.mean() if mask is None else a[mask].mean()) if (mask is None or mask.any()) else None
    return {"model_id":model,"games":count,"views":len(views),
        "draw_rate":float(draw_mask.mean()),"mean_p_draw":mean("p_draw"),
        "mean_p_draw_on_draws":mean("p_draw",draw_mask),
        "mean_p_draw_on_decisives":mean("p_draw",decis_mask),
        "total_log_loss":mean("total"),"draw_component_log_loss":mean("draw"),
        "winner_component_log_loss":mean("winner"),
        "conditional_winner_log_loss":mean("winner",decis_mask),
        "draw_brier":mean("draw_brier"),
        "draw_views":int(np.asarray(views["y_white"]==1).sum()),
        "dual_games":int((g["views"]==2).sum())}


def _aggregate_delta(base_game,new_game,model0,modelh):
    joined=base_game[["eid","t","utc_date","y_white","views"]].copy()
    metrics=("total","draw","winner","draw_brier")
    for name in metrics:
        joined["gain_"+name]=base_game[name].to_numpy()-new_game[name].to_numpy()
    is_draw=joined["y_white"].eq(1).to_numpy()
    joined["gain_draw_on_draws"]=joined["gain_draw"]*is_draw
    joined["gain_draw_on_decisives"]=joined["gain_draw"]*(~is_draw)
    joined["gain_draw_minus_winner"]=joined["gain_draw"]-joined["gain_winner"]
    summary={"model_0":model0,"model_h":modelh,"games":len(joined),
        "gain_total":float(joined.gain_total.mean()),
        "gain_draw":float(joined.gain_draw.mean()),
        "gain_winner":float(joined.gain_winner.mean()),
        "gain_draw_on_draws_per_all_game":float(joined.gain_draw_on_draws.mean()),
        "gain_draw_on_decisives_per_all_game":float(joined.gain_draw_on_decisives.mean()),
        "gain_draw_brier":float(joined.gain_draw_brier.mean()),
        "gain_draw_minus_winner":float(joined.gain_draw_minus_winner.mean()),
        "draw_component_sum_check":float(joined.gain_draw.mean()-
            joined.gain_draw_on_draws.mean()-joined.gain_draw_on_decisives.mean())}
    if abs(summary["gain_total"]-summary["gain_draw"]-summary["gain_winner"])>1e-10:
        raise ValueError("paired gain decomposition failed")
    if abs(summary["draw_component_sum_check"])>1e-10:
        raise ValueError("draw outcome contributions do not sum to draw gain")
    return joined,summary


def _bootstrap(games,columns,replicates=10000):
    blocks=games.groupby("utc_date",sort=True)[list(columns)].agg(["sum","size"])
    dates=list(blocks.index); n=len(dates)
    if n<2: return {c:(None,None) for c in columns},n
    # All components use the same date-block draws, preserving paired covariance.
    draw=np.random.default_rng(SEED).integers(n,size=(replicates,n))
    result={}
    for c in columns:
        sums=blocks[(c,"sum")].to_numpy(dtype=np.float64)
        counts=blocks[(c,"size")].to_numpy(dtype=np.float64)
        values=sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
        low,high=np.quantile(values,[0.025,0.975])
        result[c]=(float(low),float(high))
    return result,n


def _leave_one_date(games,columns,comparison):
    rows=[]
    for date,group in games.groupby("utc_date",sort=True):
        keep=games["utc_date"]!=date
        for col in columns:
            rows.append({"comparison":comparison,"skip_utc_date":date,"metric":col,
                "games_remaining":int(keep.sum()),"mean_gain":float(games.loc[keep,col].mean())})
    return rows


def _primary_group_rows(games):
    rows=[]
    dimensions=(("gap","gap"),("views","views"),("result","result"),
                ("utc_date","utc_date"),("event","eid"),("event_type","event_type"))
    source=games.copy(); source["result"]=np.where(source["y_white"]==1,"draw","decisive")
    for kind,column in dimensions:
        if column is None: continue
        for key,group in source.groupby(column,dropna=False,sort=True):
            row={"group_type":kind,"group":str(key),"games":len(group),
                "draw_games":int(group["actual_draw"].sum()),
                "gain_total":float(group["gain_total"].mean()),
                "gain_draw":float(group["gain_draw"].mean()),
                "gain_winner":float(group["gain_winner"].mean()),
                "gain_draw_on_draws_per_all_game":float(group["gain_draw_on_draws"].mean()),
                "gain_draw_on_decisives_per_all_game":float(group["gain_draw_on_decisives"].mean())}
            rows.append(row)
    return rows


def _calibration_rows(model_data):
    edges=[0,0.05,0.10,0.15,0.20,0.30,1.0000001]
    rows=[]
    for model,(views,prob,game,parts) in model_data.items():
        p=prob[:,1]; draw=(views["y_white"].to_numpy()==1).astype(np.float64)
        unique,inverse,counts=np.unique(views["g"].to_numpy(),return_inverse=True,return_counts=True)
        weights=1.0/counts[inverse]
        for i,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
            mask=(p>=left)&(p<right)
            if i==len(edges)-2: mask=(p>=left)&(p<=1.0)
            if not mask.any():
                rows.append({"model_id":model,"bin_left":left,"bin_right":right,
                    "views":0,"games":0,"weight":0.0,"mean_p_draw":None,"observed_draw_rate":None})
                continue
            rows.append({"model_id":model,"bin_left":left,"bin_right":right,
                "views":int(mask.sum()),"games":int(views.loc[mask,"g"].nunique()),
                "weight":float(weights[mask].sum()),
                "mean_p_draw":float(np.average(p[mask],weights=weights[mask])),
                "observed_draw_rate":float(np.average(draw[mask],weights=weights[mask]))})
    return rows


def _event_audit(games,event_map=None):
    urls={}; verified={}; urlcol=None; mapping=None; eid_col=None
    if event_map:
        mapping=pd.read_csv(event_map,keep_default_na=False)
        if "g" not in mapping.columns or not ({"event_id","eid"}&set(mapping.columns)):
            raise ValueError("event map needs g and event_id/eid")
        eid_col="event_id" if "event_id" in mapping.columns else "eid"
        if mapping["g"].duplicated().any(): raise ValueError("event map duplicate game IDs")
        known=mapping.set_index("g")
        if set(games.index)-set(known.index): raise ValueError("event map missing scored games")
        mapped=known.loc[games.index,eid_col].astype(int).to_numpy()
        if not np.array_equal(mapped,games["eid"].to_numpy(dtype=np.int64)):
            raise ValueError("event map eid mismatch")
        for source,target in (("start","t"),("base","base"),("inc","inc")):
            if source in mapping.columns:
                values=pd.to_numeric(known.loc[games.index,source]).to_numpy(dtype=np.int64)
                if not np.array_equal(values,games[target].to_numpy(dtype=np.int64)):
                    raise ValueError("event map source mismatch: "+source)
        urlcol=next((x for x in ("tournament_url","official_url","url","tour")
                     if x in mapping.columns),None)
        if urlcol:
            for eid,group in mapping.groupby(eid_col):
                values={str(x) for x in group[urlcol] if str(x).strip()}
                if len(values)>1: raise ValueError(f"multiple tournament URLs for eid {eid}")
                if values: urls[int(eid)]=next(iter(values))
        for eid in games["eid"].unique(): verified[int(eid)]=True
    scored={int(eid):group for eid,group in games.groupby("eid",sort=True)}
    candidates={}
    if mapping is not None:
        for eid,group in mapping.groupby(eid_col,sort=True): candidates[int(eid)]=group
    rows=[]
    for eid in sorted(set(scored)|set(candidates)):
        game=scored.get(eid)
        candidate=candidates.get(eid)
        candidate_count=0 if candidate is None else int(candidate["g"].nunique())
        if game is not None:
            dates=sorted(game["utc_date"].unique())
            controls=sorted({f"{int(b)}+{int(i)}" for b,i in zip(game["base"],game["inc"])})
            first_date,last_date=dates[0],dates[-1]
            scored_games=len(game); views=int(game["views"].sum())
            single=int((game["views"]==1).sum()); dual=int((game["views"]==2).sum())
        else:
            raw_start=pd.to_numeric(candidate["start"],errors="coerce") if "start" in candidate.columns else pd.Series(dtype=float)
            dates=sorted(pd.to_datetime(raw_start.dropna(),unit="s",utc=True).dt.strftime("%Y-%m-%d").unique())
            controls=sorted({f"{int(b)}+{int(i)}" for b,i in zip(candidate.get("base",[]),candidate.get("inc",[]))}) if candidate is not None else []
            first_date=dates[0] if dates else ""; last_date=dates[-1] if dates else ""
            scored_games=0; views=single=dual=0
        url=urls.get(eid,"")
        lower=url.lower()
        if "untitled-tuesday-practice" in lower: event_type="untitled_tuesday_practice"
        elif "untitled-tuesday" in lower: event_type="untitled_tuesday"
        elif "titled-tuesday" in lower: event_type="titled_tuesday"
        else: event_type="unknown"
        rows.append({"eid":eid,"event_type":event_type,
            "archive_candidate_games":candidate_count,
            "scored_games":scored_games,"unscored_archive_candidates":max(0,candidate_count-scored_games),
            "views":views,"single_games":single,"dual_games":dual,
            "first_utc_date":first_date,"last_utc_date":last_date,
            "time_controls":";".join(controls),"official_tournament_url":url,
            "event_map_verified":bool(verified.get(eid,False)),
            "official_url_verified":bool(url)})
    urls_verified=bool(urlcol) and set(map(int,games["eid"].unique())).issubset(urls)
    event_types={row["eid"]:row["event_type"] for row in rows}
    return rows,urls_verified,event_types


def _event_type_tables(games):
    metric_cols=("gain_total","gain_draw","gain_winner","gain_draw_on_draws",
        "gain_draw_on_decisives","gain_draw_brier","gain_draw_minus_winner")
    summary=[]; intervals=[]
    for kind,group in games.groupby("event_type",dropna=False,sort=True):
        row={"event_type":str(kind),"games":len(group),"views":int(group["views"].sum()),
            "eids":int(group["eid"].nunique()),"utc_dates":int(group["utc_date"].nunique()),
            "draw_games":int(group["actual_draw"].sum()),
            "t0l_log_loss":float(group["T0L_total"].mean()),
            "t15l_log_loss":float(group["T15L_total"].mean())}
        row.update({metric:float(group[metric].mean()) for metric in metric_cols})
        summary.append(row)
        ci,n_dates=_bootstrap(group,metric_cols)
        interval={"event_type":str(kind),"date_blocks":n_dates,"games":len(group)}
        for metric,(lo,hi) in ci.items():
            interval[metric+"_ci95_low"]=lo; interval[metric+"_ci95_high"]=hi
        intervals.append(interval)
    return summary,intervals


def _write_csv(path,rows,fields=None):
    path=Path(path)
    if fields is None: fields=list(rows[0]) if rows else []
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def self_test():
    p0=np.array([[0.54,0.10,0.36],[0.54,0.10,0.36]],dtype=np.float64)
    p15=np.array([[0.56,0.20,0.24],[0.56,0.20,0.24]],dtype=np.float64)
    y=np.array([0,1],dtype=np.int64)
    a=loss_parts(p0,y); b=loss_parts(p15,y)
    gain=a["total"]-b["total"]
    if not np.allclose(gain,[0.036368,0.693147],atol=5e-7):
        raise AssertionError(f"synthetic WDL decomposition mismatch: {gain}")
    if not np.allclose(a["total"],a["draw"]+a["winner"],atol=1e-12):
        raise AssertionError("synthetic decomposition identity failed")
    print("PASS: draw/winner decomposition and decisive/draw examples")


def _prediction_manifest(root,model_ids,override=None):
    registry=pd.read_csv(Path(root)/"reports/ablation_seed42/model_registry.csv",keep_default_na=False)
    if registry.model_id.duplicated().any(): raise ValueError("duplicate registry IDs")
    table=registry.set_index("model_id")
    paths={m:Path(root)/str(table.loc[m,"validation_score_path"])/"views.parquet" for m in model_ids}
    if override:
        custom=pd.read_csv(override,keep_default_na=False)
        if not {"model_id","path"}.issubset(custom.columns) or custom.model_id.duplicated().any():
            raise ValueError("path manifest requires unique model_id,path columns")
        for row in custom.itertuples(index=False):
            if row.model_id not in paths: raise ValueError("manifest contains unrequested model "+row.model_id)
            p=Path(row.path); paths[row.model_id]=p if p.is_absolute() else Path(root)/p
    for model,path in paths.items():
        if not path.is_file(): raise FileNotFoundError(f"missing {model} prediction: {path}")
    return paths


def run(args):
    root=Path.cwd()
    valid_path=Path(args.valid)
    if not valid_path.is_absolute(): valid_path=root/valid_path
    out=Path(args.out)
    if not out.is_absolute(): out=root/out
    if out.exists(): raise FileExistsError("choose a new draw-study output directory: "+str(out))
    fp_path=root/"reports/ablation_seed42/input_fingerprints.json"
    expected_hash=json.loads(fp_path.read_text()).get(str(Path(args.valid))) if fp_path.exists() else None
    actual_hash=sha256(valid_path)
    if expected_hash and expected_hash!=actual_hash:
        raise ValueError("validation binary hash differs from ablation manifest")
    data,expected=load_validation(valid_path)
    model_ids=GRID_IDS if args.grid else ["T0L","T15L"]
    paths=_prediction_manifest(root,model_ids,args.manifest)
    prediction_data={}
    for model,path in paths.items():
        views,prob=align_prediction(model,path,expected)
        parts=loss_parts(prob,views["y_white"].to_numpy(dtype=np.int64))
        games=_game_data(expected)
        game,parts=_model_game_losses(prob,views,games)
        prediction_data[model]=(views,prob,game,parts)
    if not args.grid:
        expected_ll={"T0L":0.798078,"T15L":0.794835}
        for model,ll in expected_ll.items():
            actual=float(prediction_data[model][2]["total"].mean())
            if abs(actual-ll)>1e-6:
                raise ValueError(f"{model} validation Log Loss {actual:.9f} differs from reported {ll:.6f}")
    out.mkdir(parents=True)
    games=prediction_data["T0L"][2].copy()
    games["T0L_total"]=prediction_data["T0L"][2]["total"].to_numpy()
    games["T0L_draw"]=prediction_data["T0L"][2]["draw"].to_numpy()
    games["T0L_winner"]=prediction_data["T0L"][2]["winner"].to_numpy()
    games["T0L_draw_brier"]=prediction_data["T0L"][2]["draw_brier"].to_numpy()
    games["T15L_total"]=prediction_data["T15L"][2]["total"].to_numpy()
    games["T15L_draw"]=prediction_data["T15L"][2]["draw"].to_numpy()
    games["T15L_winner"]=prediction_data["T15L"][2]["winner"].to_numpy()
    games["T15L_draw_brier"]=prediction_data["T15L"][2]["draw_brier"].to_numpy()
    for metric in ("total","draw","winner","draw_brier"):
        games["gain_"+metric]=games["T0L_"+metric]-games["T15L_"+metric]
    y=games["y_white"].to_numpy(dtype=np.int64)
    games["gain_draw_on_draws"]=games["gain_draw"]*(y==1)
    games["gain_draw_on_decisives"]=games["gain_draw"]*(y!=1)
    games["gain_draw_minus_winner"]=games["gain_draw"]-games["gain_winner"]
    main_scores=[]
    for model,(views,prob,game,parts) in ((m,prediction_data[m]) for m in ("T0L","T15L")):
        main_scores.append(_metric_row(model,game,views,parts))
    _write_csv(out/"scores.csv",main_scores)
    gains,intervals,loo=_comparisons(prediction_data,args.grid)
    _write_csv(out/"gains.csv",gains)
    _write_csv(out/"intervals.csv",intervals)
    _write_csv(out/"leave_one_out.csv",loo)
    base_prob=prediction_data["T0L"][1]; full_prob=prediction_data["T15L"][1]
    base_draw=base_prob[:,1]; full_draw=full_prob[:,1]
    base_r=base_prob[:,0]/np.maximum(base_prob[:,0]+base_prob[:,2],EPS)
    full_r=full_prob[:,0]/np.maximum(full_prob[:,0]+full_prob[:,2],EPS)
    hybrids={"T0L_original":(base_draw,base_r),
        "T15L_draw_only":(full_draw,base_r),"T15L_winner_only":(base_draw,full_r),
        "T15L_full":(full_draw,full_r)}
    hy_rows=[]; target=expected["y_white"].to_numpy(dtype=np.int64)
    for name,(d,r) in hybrids.items():
        p=np.column_stack(((1-d)*r,d,(1-d)*(1-r)))
        parts=loss_parts(p,target)
        game,_=_model_game_losses(p,expected,_game_data(expected))
        hy_rows.append({"experiment":name,"draw_source":"T15L" if name in ("T15L_draw_only","T15L_full") else "T0L",
            "winner_source":"T15L" if name in ("T15L_winner_only","T15L_full") else "T0L",
            "games":len(game),"views":len(expected),"total_log_loss":float(game.total.mean()),
            "draw_component_log_loss":float(game.draw.mean()),
            "winner_component_log_loss":float(game.winner.mean()),
            "draw_brier":float(game.draw_brier.mean()),
            "gain_vs_T0L":float(prediction_data["T0L"][2]["total"].mean()-game.total.mean())})
    _write_csv(out/"hybrids.csv",hy_rows)
    _write_csv(out/"calibration.csv",_calibration_rows({m:prediction_data[m] for m in ("T0L","T15L")}))
    event_rows,urls_verified,event_types=_event_audit(_game_data(expected),args.event_map)
    games["event_type"]=games["eid"].map(event_types).fillna("unknown")
    event_type_metrics,event_type_intervals=_event_type_tables(games)
    _write_csv(out/"primary_games.csv",games.to_dict(orient="records"))
    _write_csv(out/"primary_groups.csv",_primary_group_rows(games))
    _write_csv(out/"event_audit.csv",event_rows)
    _write_csv(out/"event_type_metrics.csv",event_type_metrics)
    _write_csv(out/"event_type_intervals.csv",event_type_intervals)
    prediction_hashes={m:sha256(p) for m,p in paths.items()}
    report={"analysis":"2025 archive-derived validation draw-vs-winner loss decomposition","seed":SEED,
        "validation_path":str(valid_path),"validation_sha256":actual_hash,
        "validation_games":GAMES,"validation_views":VIEWS,
        "single_view_games":SINGLE,"dual_view_games":DUAL,
        "models_scanned":len(model_ids),"grid":bool(args.grid),
        "model_prediction_paths":{m:str(p) for m,p in paths.items()},
        "model_prediction_sha256":prediction_hashes,
        "bootstrap_blocks":"UTC start date","bootstrap_replicates":10000,
        "bootstrap_seed":SEED,"event_map_supplied":bool(args.event_map),
        "official_tournament_urls_verified":urls_verified,
        "event_map_path":str(args.event_map) if args.event_map else None,
        "event_map_sha256":sha256(args.event_map) if args.event_map else None,
        "event_map_source":"read-only games.tour rows from existing monthly archive SQLite index; no API requests" if args.event_map else None,
        "event_map_is_complete_official_universe":False,
        "event_link_status":"verified from supplied event map" if urls_verified else "not supplied; event IDs, UTC dates, and time controls audited from validation pack",
        "uses_2026":False}
    (out/"run.json").write_text(json.dumps(report,indent=2)+"\n")
    summary=_summary_md(main_scores,gains,hy_rows,intervals,args.grid,bool(args.event_map),
                        urls_verified,event_rows,event_type_metrics,event_type_intervals)
    (out/"summary.md").write_text(summary+"\n")
    print(summary,flush=True)
    return 0


def _comparisons(predictions,grid):
    specs=[]
    if grid:
        for series in ("T","P"):
            for weight in WEIGHTS:
                zero=f"{series}0{weight}"
                for history in (5,10,15): specs.append((zero,f"{series}{history}{weight}","grid"))
    else:
        specs=[("T0L","T15L","primary")]
    gains=[]; intervals=[]; loo=[]
    interval_cols=("gain_total","gain_draw","gain_winner","gain_draw_on_draws",
        "gain_draw_on_decisives","gain_draw_minus_winner","gain_draw_brier")
    for model0,modelh,kind in specs:
        base=predictions[model0][2]; target=predictions[modelh][2]
        delta,point=_aggregate_delta(base,target,model0,modelh)
        point["kind"]=kind
        gains.append(point)
        ci,n_dates=_bootstrap(delta,interval_cols)
        interval={"model_0":model0,"model_h":modelh,"kind":kind,"date_blocks":n_dates}
        for metric,(lo,hi) in ci.items():
            interval[metric+"_ci95_low"]=lo; interval[metric+"_ci95_high"]=hi
        intervals.append(interval)
        loo.extend(_leave_one_date(delta,interval_cols,model0+"-"+modelh))
    return gains,intervals,loo


def _summary_md(scores,gains,hybrids,intervals,grid,event_map_supplied,urls_verified,
                event_rows,event_type_metrics,event_type_intervals):
    a=next(x for x in scores if x["model_id"]=="T0L")
    b=next(x for x in scores if x["model_id"]=="T15L")
    primary=next(x for x in gains if x["model_0"]=="T0L" and x["model_h"]=="T15L")
    ci=next(x for x in intervals if x["model_0"]=="T0L" and x["model_h"]=="T15L")
    lines=["# T0L → T15L draw/winner loss decomposition","",
        f"Validation: {GAMES:,} games, {VIEWS:,} views ({SINGLE:,} single-view; {DUAL:,} dual-view).",
        "Only existing seed-42 2025 archive-derived validation predictions were used. No model was trained or tuned; no 2026 data was read.","",
        "| Metric | T0L | T15L | Gain (T0L − T15L) | paired 95% date-block interval |",
        "|---|---:|---:|---:|---:|"]
    for label,key in (("Total Log Loss","total_log_loss"),
        ("Draw component, all games","draw_component_log_loss"),
        ("Winner component, all games","winner_component_log_loss"),
        ("Draw binary Brier","draw_brier")):
        gain_key={"Total Log Loss":"gain_total","Draw component, all games":"gain_draw",
            "Winner component, all games":"gain_winner","Draw binary Brier":"gain_draw_brier"}[label]
        ci_key=gain_key
        lines.append(f"| {label} | {a[key]:.9f} | {b[key]:.9f} | {primary[gain_key]:+.9f} | [{ci[ci_key+'_ci95_low']:+.9f}, {ci[ci_key+'_ci95_high']:+.9f}] |")
    lines.extend(["","## Where the draw-term gain comes from","",
        f"Draw loss contribution on actual draws: {primary['gain_draw_on_draws_per_all_game']:+.9f} per all game.",
        f"Draw loss contribution on decisive games: {primary['gain_draw_on_decisives_per_all_game']:+.9f} per all game.",
        f"Their sum is the draw-term gain: {primary['gain_draw']:+.9f}. Winner-term gain is {primary['gain_winner']:+.9f}; total gain is {primary['gain_total']:+.9f}.","",
        "## Hybrid probability check","",
        "| Combination | Draw source | Conditional-winner source | Log Loss | Gain vs T0L |",
        "|---|---|---|---:|---:|"])
    for h in hybrids:
        lines.append(f"| {h['experiment']} | {h['draw_source']} | {h['winner_source']} | {h['total_log_loss']:.9f} | {h['gain_vs_T0L']:+.9f} |")
    type_ci={r["event_type"]:r for r in event_type_intervals}
    lines.extend(["","## Event-type breakdown","",
        "The archive-derived validation pack is mixed. Component gains below use T0L loss minus T15L loss within each event type.",
        "| Event type | Games | Event IDs | T0L LL | T15L LL | Total gain | Draw gain | Winner gain | 95% total-gain date interval |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in event_type_metrics:
        interval=type_ci[row["event_type"]]
        lo=interval["gain_total_ci95_low"]; hi=interval["gain_total_ci95_high"]
        ci_text="—" if lo is None or hi is None else f"[{lo:+.9f}, {hi:+.9f}]"
        lines.append(f"| {row['event_type']} | {row['games']} | {row['eids']} | {row['t0l_log_loss']:.9f} | {row['t15l_log_loss']:.9f} | {row['gain_total']:+.9f} | {row['gain_draw']:+.9f} | {row['gain_winner']:+.9f} | {ci_text} |")
    lines.extend(["","## 24 paired history-length comparisons","",
        "See `gains.csv`, `intervals.csv`, and `leave_one_out.csv`. Positive gain is LL(0) − LL(h). These date-block intervals are exploratory; the same validation set was used for checkpoint selection.",
        "","## Calibration and event audit","",
        "`calibration.csv` contains model-specific draw reliability bins; `primary_groups.csv` splits primary gains by score gap, views, result, UTC date, and eid.",
        "`event_audit.csv` includes raw eid, UTC dates, scored-game counts, archive-candidate counts, and time controls. " +
        ("Official Chess.com PubAPI `tour` links were checked against the supplied read-only archive map." if urls_verified else
        ("Game-to-eid mapping and archive-derived dates/time controls were checked, but official URLs were not fully supplied." if event_map_supplied else
          "No verified event map was supplied; official URL cells are blank and the report does not claim those links were re-audited.")),
        "The archive-candidate counts are not a certified complete official-event universe; no all-event coverage rate is claimed.",
        "","The decomposition uses `gain = T0L loss − T15L loss`; positive is improvement. The component identity is checked on every view before aggregation."])
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--valid",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--grid",action="store_true")
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--event-map",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test(); return 0
    if args.valid is None or args.out is None: parser.error("--valid and --out are required")
    return run(args)


if __name__=="__main__": raise SystemExit(main())
