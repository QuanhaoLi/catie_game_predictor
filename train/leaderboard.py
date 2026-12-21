"""Build the 40-ID 2025 leaderboard from reused and newly trained predictions."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
ABLATION_REGISTRY=ROOT/"reports/ablation_seed42/model_registry.csv"
BASELINE_REPORT=ROOT/"reports/post_eval_2025_seed42_v1"
BASELINE_RUNS=ROOT/"runs/baselines_seed42"
VALID=ROOT/"datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin"
PROB_BASELINES={"B1":"diff_only","B2":"current_only"}
RULE_BASELINES={"B0a":"higher_elo","B0b":"elo400"}
NEW_IDS=("B4","B5","B6","B7")
GAMES=7724
VIEWS=8993
DUAL=1269


def output_dir():
    base=ROOT/"reports/leaderboard_2025_seed42"
    if not base.exists(): return base
    version=2
    while (ROOT/f"reports/leaderboard_2025_seed42_v{version}").exists():
        version+=1
    return ROOT/f"reports/leaderboard_2025_seed42_v{version}"


def prediction_paths():
    if not ABLATION_REGISTRY.is_file(): raise FileNotFoundError(ABLATION_REGISTRY)
    ab=pd.read_csv(ABLATION_REGISTRY,keep_default_na=False)
    if len(ab)!=32 or ab.model_id.nunique()!=32:
        raise ValueError("ablation registry must contain 32 unique P/T IDs")
    paths={}; missing=[]
    for row in ab.itertuples(index=False):
        if row.status not in ("old_scored","scored"):
            missing.append((row.model_id,"registry status: "+str(row.status)))
        paths[row.model_id]=ROOT/row.validation_score_path/"views.parquet"
    for model,filename in PROB_BASELINES.items():
        paths[model]=BASELINE_REPORT/(filename+"_views.csv")
    for model in NEW_IDS:
        paths[model]=BASELINE_RUNS/model/"validation_scores"/"views.parquet"
        summary=BASELINE_RUNS/model/"validation_scores"/"summary.json"
        if not summary.is_file(): missing.append((model,"full-validation summary missing"))
    if len(paths)!=38 or len(set(paths))!=38:
        raise ValueError("expected 38 distinct probability prediction files")
    missing.extend((m,"prediction file missing: "+str(p)) for m,p in paths.items() if not p.is_file())
    return ab,paths,missing


def _read_analysis(analysis):
    metrics=pd.read_csv(analysis/"metrics.csv")
    all_rows=metrics.loc[metrics["group"]=="all"].copy()
    if all_rows.model.duplicated().any(): raise ValueError("duplicate model metric row")
    classes=pd.read_csv(analysis/"classes.csv")
    view_class=classes.loc[classes["unit"]=="view"].set_index("model")
    game_paths={}
    for path in analysis.glob("*_games.csv"):
        game_paths[path.name[:-len("_games.csv")]]=path
    return all_rows.set_index("model"),view_class,game_paths


def _tv_mean(analysis,game_paths,metric_id):
    if metric_id not in game_paths: return None
    games=pd.read_csv(game_paths[metric_id])
    if "views" not in games or "tv" not in games: raise ValueError("missing views/tv in game metrics")
    dual=games.loc[games["views"]==2,"tv"].dropna()
    if len(dual)!=DUAL: raise ValueError(f"{metric_id}: expected {DUAL} dual-view games")
    return float(dual.mean())


def _lookup_row(model_id,metric_id,metrics,classes,game_paths):
    m=metrics.loc[metric_id]
    c=classes.loc[metric_id] if metric_id in classes.index else None
    def get(series,key):
        if series is None or key not in series: return None
        value=series[key]
        return None if pd.isna(value) else float(value)
    return {"rank":None,"model_id":model_id,"log_loss":get(m,"log_loss"),
        "brier":get(m,"brier"),"accuracy":get(m,"accuracy"),
        "macro_f1":get(c,"macro_f1"),"draw_recall":get(c,"draw_recall"),
        "mean_tv":_tv_mean(None,game_paths,metric_id) if metric_id not in RULE_BASELINES.values() else None,
        "score_mse":get(m,"score_mse"),"games":int(m["games"]),"views":int(m["views"]),
        "dual_games":DUAL}


def _registry(out,ab,paths,analysis):
    rows=[]
    rows.extend([
        {"model_id":"B0a","legacy_alias":"","model_kind":"higher-rated-side rule",
         "train_path":"","validation_path":str(VALID),"prediction_path":"computed by post_eval tool",
         "checkpoint_path":"","config":"fixed rule; tie predicts draw","status":"reused_rule"},
        {"model_id":"B0b","legacy_alias":"","model_kind":"classic Elo 400 expected-score baseline",
         "train_path":"","validation_path":str(VALID),"prediction_path":"computed by post_eval tool",
         "checkpoint_path":"","config":"fixed Elo 400 formula","status":"reused_rule"}])
    for model,filename in PROB_BASELINES.items():
        rows.append({"model_id":model,"legacy_alias":"","model_kind":"WDL probability regression",
            "train_path":"datasets/blitz_wdl_v2/development/train/train.bin",
            "validation_path":str(VALID),"prediction_path":str(paths[model]),"checkpoint_path":"",
            "config":str(BASELINE_REPORT/"parameters.json"),"status":"reused_saved_probability"})
    for r in ab.to_dict(orient="records"):
        rows.append({"model_id":r["model_id"],"legacy_alias":r.get("legacy_alias","") or "",
            "model_kind":r["model_size"]+" Transformer","train_path":r["train_path"],
            "validation_path":str(VALID),"prediction_path":str(paths[r["model_id"]]),
            "checkpoint_path":r["checkpoint_path"],
            "config":f"history={r['history_length']}; weight={r['weight_mode']}; seed=42",
            "status":"reused_checkpoint"})
    for model in NEW_IDS:
        d=BASELINE_RUNS/model
        meta=json.loads((d/"meta.json").read_text())
        checkpoint={"B4":"model.joblib","B5":"model.cbm","B6":"model.ubj","B7":"model.pt"}[model]
        config={k:meta.get(k) for k in meta if k not in
            ("mu","sd","train_sha256","valid_sha256")}
        config.setdefault("train_rating_proxy","mixed_rating_proxy_v1")
        config.setdefault("validation_rating_proxy","lagged_both_v1")
        rows.append({"model_id":model,"legacy_alias":"","model_kind":"four-feature WDL baseline",
            "train_path":meta["train_path"],"validation_path":str(VALID),
            "prediction_path":str(paths[model]),"checkpoint_path":str(d/checkpoint),
            "config":json.dumps(config,sort_keys=True),
            "status":"trained_and_scored"})
    if len(rows)!=40 or len({r["model_id"] for r in rows})!=40:
        raise ValueError("registry must contain exactly 40 unique IDs")
    fields=list(rows[0])
    with (out/"model_registry.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    return rows


def _format(value,precision=6,percent=False):
    if value is None or pd.isna(value): return "—"
    if percent: return f"{float(value)*100:.2f}%"
    return f"{float(value):.{precision}f}"


def _missing_report(out,missing):
    out.mkdir(parents=True,exist_ok=False)
    rows=[{"model_id":m,"reason":reason} for m,reason in missing]
    with (out/"missing_models.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=("model_id","reason")); writer.writeheader(); writer.writerows(rows)
    lines=["# Leaderboard incomplete","","No ranking was published because one or more same-sample predictions are missing.","",
           "| Model | Reason |","|---|---|"]
    lines.extend(f"| {m} | {reason} |" for m,reason in missing)
    (out/"leaderboard.md").write_text("\n".join(lines)+"\n")
    print("INCOMPLETE",out,missing,flush=True)


def build_leaderboard():
    out=output_dir()
    ab,paths,missing=prediction_paths()
    if missing:
        _missing_report(out,missing)
        return out
    # The final analysis tool rejects key/label/probability mismatches and uses one fixed set.
    subprocess.run([sys.executable,str(ROOT/"post_eval_tools/tt_post_eval.py"),"--self-test"],
        cwd=ROOT,check=True)
    out.mkdir(parents=True,exist_ok=False)
    analysis=out/"analysis"
    view_args=[f"{model}={path}" for model,path in paths.items()]
    command=[sys.executable,str(ROOT/"post_eval_tools/tt_post_eval.py"),
        "--valid",str(VALID.relative_to(ROOT)),"--out",str(analysis.relative_to(ROOT)),
        "--views",*view_args]
    subprocess.run(command,cwd=ROOT,check=True)
    if not (analysis/"COMPLETE").is_file(): raise RuntimeError("post-evaluation did not finish")
    metrics,classes,game_paths=_read_analysis(analysis)
    model_alias={"higher_elo":"B0a","elo400":"B0b"}
    rows=[_lookup_row(alias,internal,metrics,classes,game_paths)
          for internal,alias in model_alias.items()]
    rows.extend(_lookup_row(model,model,metrics,classes,game_paths)
                for model in sorted(paths))
    probability=[r for r in rows if r["model_id"] not in RULE_BASELINES]
    if len(probability)!=38: raise ValueError(f"expected 38 probability models, got {len(probability)}")
    for row in probability:
        if row["log_loss"] is None or row["brier"] is None:
            raise ValueError(f"missing probability metrics for {row['model_id']}")
        if (row["games"],row["views"],row["dual_games"])!=(GAMES,VIEWS,DUAL):
            raise ValueError(f"wrong validation denominator for {row['model_id']}")
    expected_ll={"B2":0.802260,"T0U":0.797737,"T15L":0.794835}
    by_id={r["model_id"]:r for r in probability}
    for model,expected in expected_ll.items():
        actual=by_id[model]["log_loss"]
        if abs(actual-expected)>1e-6:
            raise ValueError(f"{model} Log Loss {actual:.12f} is outside the 1e-6 reference tolerance around {expected:.6f}")
    probability.sort(key=lambda r:(r["log_loss"],r["brier"],r["model_id"]))
    for rank,row in enumerate(probability,1): row["rank"]=rank
    rules=[r for r in rows if r["model_id"] in RULE_BASELINES]
    for row in rules: row["rank"]="—"
    final=probability+sorted(rules,key=lambda r:r["model_id"])
    fields=("rank","model_id","log_loss","brier","accuracy","macro_f1",
            "draw_recall","mean_tv","score_mse","games","views","dual_games")
    with (out/"leaderboard.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(final)
    by_id={r["model_id"]:r for r in probability}
    deltas=[]
    for model in NEW_IDS:
        for reference in ("B2","T0U","T15L"):
            deltas.append({"model_id":model,"reference":reference,
                "delta_log_loss_model_minus_reference":by_id[model]["log_loss"]-by_id[reference]["log_loss"]})
    with (out/"deltas.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(deltas[0])); writer.writeheader(); writer.writerows(deltas)
    _registry(out,ab,paths,analysis)
    md=["# Blitz WDL leaderboard · 2025 development validation","",
        "40 unique IDs. The 38 probability models are ranked by unrounded game-equal Log Loss, then Brier, then model ID. B0a/B0b are unranked and appear at the bottom.",
        "The common sample is 7,724 games / 8,993 views, including 1,269 dual-view and 6,455 single-view games. Per-view keys, labels, event IDs, times, and probabilities were checked against the full validation binary.",
        "B1/B2 reuse their saved aligned predictions and parameters. B3 is the legacy alias of T0L, not an additional ID. No 2026 TT data was used.",
        "Training ratings use `mixed_rating_proxy_v1`; the opponent post-game rating in that proxy may be label-related. Validation ratings use `lagged_both_v1`.","",
        "| Rank | Model ID | Log Loss ↓ | Brier ↓ | Accuracy ↑ | Macro F1 ↑ | Draw Recall ↑ | Mean TV | Score MSE ↓ |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in final:
        md.append("| "+" | ".join((str(r["rank"]),r["model_id"],_format(r["log_loss"]),
            _format(r["brier"]),_format(r["accuracy"],percent=True),
            _format(r["macro_f1"],percent=True),_format(r["draw_recall"],percent=True),
            _format(r["mean_tv"]),_format(r["score_mse"])))+" |")
    md.extend(["","## B4-B7 deltas","","Delta is new model minus reference; negative means lower Log Loss for the new model.",
        "| Model | B2 | T0U | T15L |","|---|---:|---:|---:|"])
    dmap={(r["model_id"],r["reference"]):r["delta_log_loss_model_minus_reference"] for r in deltas}
    for model in NEW_IDS:
        md.append(f"| {model} | {dmap[(model,'B2')]:+.9f} | {dmap[(model,'T0U')]:+.9f} | {dmap[(model,'T15L')]:+.9f} |")
    event_note="The validation pack contains archived Titled Tuesday, Untitled Tuesday, and practice records."
    event_audit=ROOT/"reports/draw_2025_primary_v5/event_audit.csv"
    if event_audit.is_file():
        audit=pd.read_csv(event_audit)
        counts=audit.groupby("event_type")["scored_games"].sum().to_dict()
        event_note="The validation pack is mixed: "+", ".join(
            f"{k} {int(v)} games" for k,v in sorted(counts.items()))+"; see the draw-study event audit."
    md.extend(["","B5 is a four-feature CatBoost WDL adaptation with the project-specified hyperparameters; the conceptual reference is Chess.com’s [Fair Play report on outcome prediction for Titled Tuesday](https://www.chess.com/blog/FairPlay/chess-com-fair-play-report-estimating-cheating-rates-in-titled-tuesday).",
        "B4 uses all 300 trees. B5/B6 use their best early-stopping iteration. B7 uses T0U train-only standardization and T0U optimizer, batch, budget, and selection rule.",
        event_note+" This is the fixed project validation pack, not a pure official-TT-only sample.",
        "`analysis/coverage.csv` has no independent full-event universe, so no all-event coverage rate is claimed. The `analysis/` directory contains full post-evaluation diagnostics."])
    (out/"leaderboard.md").write_text("\n".join(md)+"\n")
    print("LEADERBOARD_COMPLETE",out,"rows",len(final),"ranked",len(probability),flush=True)
    return out


def main():
    out=build_leaderboard()
    if not (out/"leaderboard.csv").is_file(): raise SystemExit(1)


if __name__=="__main__": main()
