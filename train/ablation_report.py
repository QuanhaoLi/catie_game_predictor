"""Build auditable metrics and matrices for the history-length ablation."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.pack import readbin

WEIGHT_CODES=("U","L","E","C")
HISTORY_LENGTHS=(15,10,5,0)


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def _expected_validation(path):
    data=readbin(path)
    side=np.asarray(data["side"],dtype=np.int64)
    y=np.asarray(data["y"],dtype=np.int64)
    rows=pd.DataFrame({"g":data["g"].astype(np.int64),"side":side,
        "eid":data["eid"].astype(np.int64),"t":data["t"].astype(np.int64),
        "y_white":np.where(side==0,y,2-y).astype(np.int64)})
    return data,rows.sort_values(["g","side"]).reset_index(drop=True)


def _align_predictions(path,expected):
    p=Path(path)
    views_path=p/"views.parquet"
    summary_path=p/"summary.json"
    games_path=p/"games.parquet"
    if not (views_path.is_file() and summary_path.is_file() and games_path.is_file()):
        return None,"missing prediction output"
    views=pd.read_parquet(views_path)
    needed={"g","side","eid","t","y_white","pW","pD","pL"}
    if not needed.issubset(views.columns):
        return None,"missing prediction columns"
    if views.duplicated(["g","side"]).any() or len(views)!=len(expected):
        return None,"duplicate or wrong number of prediction keys"
    aligned=views.set_index(["g","side"]).reindex(
        pd.MultiIndex.from_frame(expected[["g","side"]])).reset_index()
    aligned=aligned.rename(columns={"level_0":"g","level_1":"side"})
    for col in ("eid","t","y_white"):
        if not np.array_equal(aligned[col].to_numpy(),expected[col].to_numpy()):
            return None,"prediction target mismatch: "+col
    probs=aligned[["pW","pD","pL"]].to_numpy(float)
    if (not np.isfinite(probs).all() or (probs<0).any() or (probs>1).any()
        or not np.allclose(probs.sum(axis=1),1,atol=1e-6,rtol=0)):
        return None,"invalid probability rows"
    return (aligned,pd.read_parquet(games_path),json.loads(summary_path.read_text())),None


def _classification_metrics(views):
    y=views["y_white"].to_numpy(dtype=np.int64)
    p=views[["pW","pD","pL"]].to_numpy(float)
    pred=p.argmax(axis=1)
    counts=views.groupby("g").size()
    w=views["g"].map(1.0/counts).to_numpy(float)
    confusion=np.zeros((3,3),dtype=np.float64)
    np.add.at(confusion,(y,pred),w)
    den=confusion.sum(axis=0)+confusion.sum(axis=1)
    f1=np.divide(2*np.diag(confusion),den,out=np.zeros(3),where=den>0)
    draw_total=confusion[1,:].sum()
    return {"macro_f1":float(f1.mean()),
            "draw_recall":float(confusion[1,1]/draw_total) if draw_total else None}


def _model_ids(config):
    ids=[]
    for series in ("T","P"):
        for history in HISTORY_LENGTHS:
            for weight in WEIGHT_CODES:
                ids.append(f"{series}{history}{weight}")
    return ids


def collect_metrics(config):
    root=Path.cwd()
    expected_data,expected=_expected_validation(config["validation_scoring"])
    rows=[]
    for model_id in _model_ids(config):
        series=model_id[0]
        history=int(model_id[1:-1])
        weight_code=model_id[-1]
        series_cfg=config["series"][series]
        old=history==15
        if old:
            mode=config["weights"][weight_code]
            run=Path(series_cfg["old_run"])/mode
            checkpoint=run/"model.pt"
            score=(run/("validation_scores" if series=="T" else
                       "validation_scores_full_2025_tt"))
        else:
            run=Path(config["output_root"])/model_id
            checkpoint=run/"model.pt"
            score=run/"validation_scores"
        ckmeta={}
        if checkpoint.is_file():
            try: ckmeta=json.loads((checkpoint.parent/"meta.json").read_text())
            except (OSError,ValueError): ckmeta={}
        row={"model_id":model_id,"series":series,"history_length":history,
             "weight_code":weight_code,"weight_mode":config["weights"][weight_code],
             "model_size":series_cfg["model_size"],"params":series_cfg["params"],
             "train_views":series_cfg["train_views"],"active_views":ckmeta.get("active"),
             "checkpoint_path":str(checkpoint),
             "checkpoint_sha256":sha256(checkpoint) if checkpoint.is_file() else None,
             "validation_path":str(score),"games":None,"views":None,"dual_games":None,
             "log_loss":None,"brier":None,"accuracy":None,"macro_f1":None,
             "draw_recall":None,"fused_log_loss":None,"mean_dual_view_tv":None,
             "status":"missing","missing_reason":None}
        if not checkpoint.is_file():
            row["missing_reason"]="checkpoint missing"
            rows.append(row); continue
        aligned,error=_align_predictions(score,expected)
        if error:
            row["missing_reason"]=error
            rows.append(row); continue
        views,games,summary=aligned
        if int(summary.get("games",-1))!=7724 or int(summary.get("views",-1))!=8993:
            row["missing_reason"]="score summary has unexpected validation size"
            rows.append(row); continue
        metrics=summary["game_mean"]
        class_metrics=_classification_metrics(views)
        dual=games.loc[games["views"]==2,"tv"].dropna()
        row.update({"games":int(summary["games"]),"views":int(summary["views"]),
            "dual_games":int((games["views"]==2).sum()),"log_loss":float(metrics["ll"]),
            "brier":float(metrics["brier"]),"accuracy":float(metrics["acc"]),
            "macro_f1":class_metrics["macro_f1"],"draw_recall":class_metrics["draw_recall"],
            "fused_log_loss":float(metrics["fused_ll"]),
            "mean_dual_view_tv":float(dual.mean()) if len(dual) else None,
            "status":"scored","missing_reason":None})
        rows.append(row)
    return rows,expected_data


def _fmt(value):
    return "—" if value is None or pd.isna(value) else f"{float(value):.6f}"


def _matrix(rows,series,metric):
    lookup={(r["history_length"],r["weight_code"]):r.get(metric) for r in rows
            if r["series"]==series and r["status"]=="scored"}
    lines=["| History | U | L | E | C |","|---:|---:|---:|---:|---:|"]
    for h in HISTORY_LENGTHS:
        values=[_fmt(lookup.get((h,w))) for w in WEIGHT_CODES]
        lines.append("| "+str(h)+" | "+" | ".join(values)+" |")
    return "\n".join(lines)


def write_report(config):
    rows,_=_collect_and_write(config)
    report_root=Path(config["report_root"])
    scored=sum(r["status"]=="scored" for r in rows)
    lines=["# History-length ablation · seed 42","",
        f"Scored {scored}/32 models on the same 2025 TT validation pack: 7,724 games and 8,993 views.",
        "The 8 existing 15-game checkpoints were reused. The 24 new checkpoints are trained from scratch.",
        "Legacy name B3 maps to T0L; B0a, B0b, B1, and B2 are unchanged.",
        "No 2026 TT data is referenced.",""]
    for series in ("T","P"):
        lines.extend([f"## {series} · Log Loss","",_matrix(rows,series,"log_loss"),""])
        for label,metric in (("Brier","brier"),("Accuracy","accuracy"),
            ("Macro F1","macro_f1"),("Draw Recall","draw_recall"),
            ("Dual-view average TV","mean_dual_view_tv")):
            lines.extend([f"### {series} · {label}","",_matrix(rows,series,metric),""])
        lines.extend([f"### {series} · History gain (LL(0) − LL(h))","",
                      "Positive values mean adding history improves Log Loss.","",
                      "| History | U | L | E | C |","|---:|---:|---:|---:|---:|"])
        lookup={(r["history_length"],r["weight_code"]):r.get("log_loss") for r in rows
                if r["series"]==series and r["status"]=="scored"}
        for h in (15,10,5):
            vals=[]
            for w in WEIGHT_CODES:
                zero=lookup.get((0,w)); hist=lookup.get((h,w))
                vals.append(_fmt(zero-hist) if zero is not None and hist is not None else "—")
            lines.append("| "+str(h)+" | "+" | ".join(vals)+" |")
        lines.append("")
    lines.extend(["## Missing or failed models",""])
    missing=[r for r in rows if r["status"]!="scored"]
    if missing:
        lines.extend(["| Model | Status | Reason |","|---|---|---|"])
        lines.extend(f"| {r['model_id']} | {r['status']} | {r['missing_reason'] or 'no score'} |" for r in missing)
    else:
        lines.append("None.")
    lines.extend(["","Metrics use one game as one unit. Draw Recall and Macro F1 weight each view by the reciprocal of its game's view count. Dual-view TV is averaged only over games with both predictions. See `model_registry.csv` and `metrics.csv` for checkpoint and run metadata."])
    (report_root/"summary.md").write_text("\n".join(lines)+"\n")
    return rows


def _collect_and_write(config):
    rows,_=collect_metrics(config)
    root=Path(config["report_root"])
    root.mkdir(parents=True,exist_ok=True)
    path=root/"metrics.csv"
    fields=list(rows[0]) if rows else []
    with path.open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    return rows,None
