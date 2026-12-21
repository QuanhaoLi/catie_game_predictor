"""Generate the frozen B2 and B6 probabilities for the 3+0 sample on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.pack import readbin
from Blitz_2025_3p0_10k.audit import audit,check,white_labels

ROOT=Path(__file__).resolve().parents[1]
PARAMS=ROOT/"reports/post_eval_2025_seed42_v1/parameters.json"
B6_MODEL=ROOT/"runs/baselines_seed42/B6/model.ubj"
B6_META=ROOT/"runs/baselines_seed42/B6/meta.json"
BASELINE_VIEWS=ROOT/"reports/post_eval_2025_seed42_v1/current_only_views.csv"
B6_VALID_VIEWS=ROOT/"runs/baselines_seed42/B6/validation_scores/views.parquet"
VALID=ROOT/"datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin"


def _softmax(logits):
    z=np.asarray(logits,dtype=np.float64)
    z-=z.max(axis=1,keepdims=True)
    p=np.exp(z)
    return p/p.sum(axis=1,keepdims=True)


def _probability_order(p):
    p=np.asarray(p,dtype=np.float64)
    check(p.ndim==2 and p.shape[1]==3 and np.isfinite(p).all() and (p>=0).all()
          and (p<=1).all() and np.allclose(p.sum(1),1,rtol=0,atol=1e-6),"Bad WDL probabilities")
    return p


def _white_frame(z,p):
    p=_probability_order(p)
    check(len(p)==len(z),"Prediction row count mismatch")
    frame=pd.DataFrame({k:z[k].copy() for k in ("g","side","t")})
    frame["y_white"]=white_labels(z)
    frame[["pW","pD","pL"]]=p
    check(not frame.duplicated(["g","side"]).any(),"Duplicate game/side output")
    return frame


def _b2_prob(z,params):
    cfg=params["current_only"]
    q=z["x"][:,15,:]
    sign=np.where(z["side"]==0,1.0,-1.0)
    d_white=q[:,0].astype(np.float64)*sign
    u=float(cfg["a"])*d_white/400.0
    v=np.full(len(z),float(cfg["b"]),dtype=np.float64)
    cols={"mean":q[:,1],"base":q[:,5],"inc":q[:,6]}
    for name,item in cfg["extra"].items():
        v+=float(item["weight"])*(cols[name]-float(item["mu"]))/float(item["sd"])
    return _softmax(np.column_stack((u,v,-u)))


def _b6_prob(z,model,meta):
    import xgboost as xgb
    q=z["x"][:,15,:]
    features=np.asarray(q[:,[0,1,5,6]],dtype=np.float32)
    booster=xgb.Booster(); booster.load_model(str(model)); booster.set_param({"device":"cpu"})
    own=booster.predict(xgb.DMatrix(features),iteration_range=(0,int(meta["best_iteration"])+1))
    own=_probability_order(own).copy()
    black=z["side"]==1
    own[black]=own[black,::-1]
    return own


def _aligned_saved(path,z):
    frame=pd.read_parquet(path) if Path(path).suffix==".parquet" else pd.read_csv(path)
    check(len(frame)==len(z) and not frame.duplicated(["g","side"]).any(),"Bad validation prediction file")
    frame=frame.set_index(["g","side"]).reindex(pd.MultiIndex.from_arrays((z["g"],z["side"])))
    check(np.array_equal(frame["t"].to_numpy(),z["t"])
          and np.array_equal(frame["y_white"].to_numpy(),white_labels(z)),"Validation key/label mismatch")
    return frame[["pW","pD","pL"]].to_numpy(dtype=np.float64)


def _verify_saved_predictions():
    valid=readbin(VALID)
    params=json.loads(PARAMS.read_text())
    b2=_probability_order(_b2_prob(valid,params))
    b2_saved=_aligned_saved(BASELINE_VIEWS,valid)
    check(np.allclose(b2,b2_saved,rtol=0,atol=1e-6),
          f"B2 parameter inference differs from saved 2025 views; max abs={np.max(np.abs(b2-b2_saved))}")
    meta=json.loads(B6_META.read_text())
    b6=_b6_prob(valid,B6_MODEL,meta)
    b6_saved=_aligned_saved(B6_VALID_VIEWS,valid)
    check(np.allclose(b6,b6_saved,rtol=0,atol=1e-6),
          f"B6 native Booster inference differs from saved 2025 views; max abs={np.max(np.abs(b6-b6_saved))}")
    print("PASS | B2 frozen parameter inference matches saved 2025 predictions")
    print("PASS | B6 best-iteration Booster inference matches saved 2025 predictions")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project-root",type=Path,default=ROOT)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    root=args.project_root.expanduser().resolve()
    z,e=audit()
    params=json.loads((root/"reports/post_eval_2025_seed42_v1/parameters.json").read_text())
    b6_model=root/"runs/baselines_seed42/B6/model.ubj"
    b6_meta=json.loads((root/"runs/baselines_seed42/B6/meta.json").read_text())
    check(b6_model.is_file() and b6_meta.get("seed")==42,"Missing frozen B6 checkpoint")
    _verify_saved_predictions()
    out=args.out if args.out.is_absolute() else root/args.out
    out.mkdir(parents=True,exist_ok=False)
    _white_frame(z,_b2_prob(z,params)).to_parquet(out/"B2.parquet",index=False)
    _white_frame(z,_b6_prob(z,b6_model,b6_meta)).to_parquet(out/"B6.parquet",index=False)
    print("Saved B2 and B6 3+0 predictions to",out,flush=True)


if __name__=="__main__": main()
