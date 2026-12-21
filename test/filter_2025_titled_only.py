"""Re-score the saved seed-42 predictions on official 2025 Titled Tuesday only.

This filters existing predictions and recomputes metrics. It never loads a
checkpoint or reruns model inference.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.pack import ROW,readbin
from post_eval_tools import tt_post_eval

ROOT=Path(__file__).resolve().parents[1]
REGISTRY=ROOT/"reports/leaderboard_2025_seed42_v5/model_registry.csv"
EVENT_AUDIT=ROOT/"reports/draw_2025_primary_v5/event_audit.csv"
VALID=ROOT/"datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin"
PROB_IDS=("B1","B2",*(f"{s}{h}{w}" for s in ("P","T")
    for h in (15,10,5,0) for w in "ULEC"),"B4","B5","B6","B7")


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()


def new_output(base):
    base=Path(base)
    if not base.exists(): return base
    n=2
    while base.with_name(base.name+f"_v{n}").exists(): n+=1
    return base.with_name(base.name+f"_v{n}")


def event_ids():
    audit=pd.read_csv(EVENT_AUDIT)
    good=audit.loc[(audit.event_type=="titled_tuesday") & audit.event_map_verified.astype(bool)
        & audit.official_url_verified.astype(bool) & (audit.scored_games>0)]
    ids=set(map(int,good.eid))
    if len(ids)!=9 or int(good.scored_games.sum())!=7204:
        raise ValueError(f"unexpected official Titled Tuesday audit: {len(ids)} events, {good.scored_games.sum()} games")
    return ids,good


def _read_prediction(path):
    path=Path(path)
    return pd.read_parquet(path) if path.suffix.lower()==".parquet" else pd.read_csv(path)


def _fmt(value,precision=6,percent=False):
    if value is None or pd.isna(value): return "—"
    return f"{float(value)*100:.2f}%" if percent else f"{float(value):.{precision}f}"


def build(out):
    registry=pd.read_csv(REGISTRY,keep_default_na=False)
    if len(registry)!=40 or registry.model_id.nunique()!=40:
        raise ValueError("source registry must contain 40 unique model IDs")
    ids,events=event_ids()
    full=readbin(VALID)
    mask=np.isin(full["eid"],np.fromiter(ids,dtype=np.int64))
    filtered=full[mask]
    games=np.unique(filtered["g"])
    if (len(games),len(filtered),len(np.unique(filtered["eid"])))!=(7204,8462,9):
        raise ValueError(f"bad titled-only filter: {len(games)} games / {len(filtered)} views / {len(np.unique(filtered['eid']))} events")

    out=Path(out)
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    pred_dir=out/"pred"; pred_dir.mkdir()
    inputs=out/"inputs"; inputs.mkdir()
    filtered_path=inputs/"valid_titled_only.bin"
    filtered.tofile(filtered_path)
    valid=tt_post_eval.load_data(filtered_path,True)
    selected=set(map(int,valid.g))
    views={}
    for row in registry.to_dict(orient="records"):
        model=row["model_id"]
        if model not in PROB_IDS: continue
        source=Path(row["prediction_path"])
        if not source.is_absolute(): source=ROOT/source
        if not source.is_file(): raise FileNotFoundError(f"{model}: {source}")
        frame=_read_prediction(source)
        frame=frame.loc[frame.g.isin(selected)].copy()
        if len(frame)!=len(valid) or frame.duplicated(["g","side"]).any():
            raise ValueError(f"{model}: filtered prediction row count or keys differ")
        path=pred_dir/(model+".parquet")
        frame.to_parquet(path,index=False)
        tt_post_eval.external(path,valid)
        views[model]=path

    analysis=out/"analysis"
    tt_post_eval.self_test()
    metrics,pairs=tt_post_eval.run(valid,None,views,analysis)
    if not (analysis/"COMPLETE").is_file(): raise RuntimeError("filtered post-evaluation did not complete")
    metric=metrics.loc[metrics.group=="all"].set_index("model")
    classes=pd.read_csv(analysis/"classes.csv")
    classes=classes.loc[classes.unit=="view"].set_index("model")
    aliases={"higher_elo":"B0a","elo400":"B0b"}
    rows=[]
    for internal,model in aliases.items():
        m=metric.loc[internal]; c=classes.loc[internal] if internal in classes.index else None
        rows.append({"rank":"—","model_id":model,"log_loss":None,"brier":None,
            "accuracy":m.get("accuracy") if model=="B0a" else None,
            "macro_f1":c.get("macro_f1") if c is not None else None,
            "draw_recall":c.get("draw_recall") if c is not None else None,
            "mean_tv":None,"score_mse":None if model=="B0a" else m.get("score_mse"),
            "games":int(m.games),"views":int(m.views),"dual_games":1258})
    prob=[]
    for model in PROB_IDS:
        m=metric.loc[model]; c=classes.loc[model]
        game_path=analysis/(model+"_games.csv")
        game=pd.read_csv(game_path)
        dual=game.loc[game.views==2,"tv"].dropna()
        if len(dual)!=1258: raise ValueError(f"{model}: expected 1,258 dual-view games, got {len(dual)}")
        prob.append({"rank":None,"model_id":model,"log_loss":float(m.log_loss),
            "brier":float(m.brier),"accuracy":float(m.accuracy),
            "macro_f1":float(c.macro_f1),"draw_recall":float(c.draw_recall),
            "mean_tv":float(dual.mean()),"score_mse":float(m.score_mse),
            "games":int(m.games),"views":int(m.views),"dual_games":1258})
    prob.sort(key=lambda r:(r["log_loss"],r["brier"],r["model_id"]))
    for rank,row in enumerate(prob,1): row["rank"]=rank
    final=prob+sorted(rows,key=lambda r:r["model_id"])
    fields=("rank","model_id","log_loss","brier","accuracy","macro_f1","draw_recall",
        "mean_tv","score_mse","games","views","dual_games")
    with (out/"leaderboard.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(final)
    registry["filtered_prediction_path"]=[str(pred_dir/(m+".parquet")) if m in PROB_IDS else ""
        for m in registry.model_id]
    registry["filtered_status"]=["saved_predictions_filtered" if m in PROB_IDS else "rule_recomputed"
        for m in registry.model_id]
    registry.to_csv(out/"model_registry.csv",index=False)
    lines=["# 2025 Titled Tuesday only · seed 42","",
        "This report filters the existing 2025 mixed-validation predictions to the nine verified official Titled Tuesday events. No model was retrained or rerun. B0a/B0b rules were recalculated on the filtered source features.",
        "| Events | Games | Views | Single-view | Dual-view |","|---:|---:|---:|---:|---:|",
        f"| 9 | {len(games)} | {len(filtered)} | {int((valid.groupby('g').g.transform('size')==1).sum())} | 1,258 |","",
        "| Rank | Model | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw Recall ↑ | Mean TV | Score MSE ↓ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in final:
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            r["rank"],r["model_id"],_fmt(r["log_loss"]),_fmt(r["brier"]),_fmt(r["accuracy"],percent=True),
            _fmt(r["macro_f1"],percent=True),_fmt(r["draw_recall"],percent=True),
            _fmt(r["mean_tv"]),_fmt(r["score_mse"])))
    top=next(r for r in final if r["model_id"]=="T15L")
    zero=next(r for r in final if r["model_id"]=="T0L")
    lines.extend(["","Filtered histories retain the same WDL class orientation and per-game view weighting as the original leaderboard.",
        f"T0L−T15L Log Loss = {float(zero['log_loss'])-float(top['log_loss']):+.6f}; positive values favor T15L.",
        "The mixed validation contained Untitled Tuesday and practice events; this output scores only official Titled Tuesday.",
        "`analysis/` contains group metrics and diagnostics; `pred/` contains the 38 filtered probability files."])
    (out/"summary.md").write_text("\n".join(lines)+"\n")
    (out/"source_manifest.json").write_text(json.dumps({"source_registry":str(REGISTRY),
        "source_validation":str(VALID),"source_validation_sha256":sha256(VALID),
        "selected_event_ids":sorted(ids),"selected_scored_games":len(games),
        "selected_views":len(filtered),"models_reinferred":0,"rule_models_recomputed":["B0a","B0b"]},indent=2)+"\n")
    print("TITLED_ONLY_COMPLETE",out,"events",len(ids),"games",len(games),"views",len(filtered),"models",len(final))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("reports/leaderboard_2025_titled_only_seed42"))
    args=ap.parse_args()
    out=args.out if args.out.is_absolute() else ROOT/args.out
    build(out)


if __name__=="__main__": main()
