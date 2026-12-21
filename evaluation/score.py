"""Evaluate a single checkpoint. Feed a target-only event file, never all of 2026."""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_transformer.T_P_model.model import WDL
from train_transformer.T_P_model.fit import predict
from data_processing.pack import readbin

def score(data,prob,out):
    out.mkdir(parents=True,exist_ok=False)
    if not np.isfinite(prob).all() or not np.allclose(prob.sum(axis=1),1) or (prob<0).any():
        raise ValueError("bad probabilities")
    side = data["side"].copy()
    black = side==1
    p = prob.copy()
    p[black] = p[black,::-1]
    y = np.where(black,2-data["y"],data["y"])
    df = pd.DataFrame({k:data[k].copy() for k in ("g","eid","pid","side","t","r")})
    df["y_white"] = y
    cols = ["pW","pD","pL"]
    df[cols] = p
    onehot = np.eye(3)[y]
    df["ll"] = -np.log(p[np.arange(len(p)),y].clip(1e-15,1))
    df["brier"] = ((p-onehot)**2).sum(1)
    df["acc"] = (p.argmax(1)==y).astype(float)
    grp = df.groupby("g",sort=True)
    if (df.duplicated(["g","side"]).any() or (grp["y_white"].nunique()!=1).any()
        or (grp["eid"].nunique()!=1).any() or (grp["t"].nunique()!=1).any()):
        raise ValueError("duplicate or inconsistent views")
    game = grp[["eid","y_white","t"]].first()
    game["views"] = grp.size()
    game[["ll","brier","acc"]] = grp[["ll","brier","acc"]].mean()
    game[cols] = grp[cols].mean()
    game["tv"] = ((grp[cols].max()-grp[cols].min()).sum(1)/2).where(game.views==2)
    q = game[cols].to_numpy()
    target = game.y_white.to_numpy()
    game["fused_ll"] = -np.log(q[np.arange(len(q)),target].clip(1e-15,1))
    game["fused_brier"] = ((q-np.eye(3)[target])**2).sum(1)
    game["fused_acc"] = (q.argmax(1)==target).astype(float)
    if (game.fused_ll > game.ll+1e-10).any():
        raise ValueError("check probability fusion")
    metrics = ["ll","brier","acc","fused_ll","fused_brier","fused_acc"]
    e = game.groupby("eid")[metrics].mean()
    e["games"] = game.groupby("eid").size()
    s = dict(games=len(game),views=len(df),pairs=int((game.views==2).sum()),
             game_mean=game[metrics].mean().to_dict(),event_mean=e[metrics].mean().to_dict())
    df.to_parquet(out/"views.parquet",index=False)
    game.reset_index().to_parquet(out/"games.parquet",index=False)
    e.to_csv(out/"events.csv")
    (out/"summary.json").write_text(json.dumps(s,indent=2))
    print(s)

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("data")
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",default="cuda:0")
    a = parser.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    model = WDL(ck.get("meta",{}).get("model_size","full"),
                ck.get("meta",{}).get("history_length",15)).to(a.device)
    model.load_state_dict(ck["model"])
    data = readbin(a.data)
    mu,sd = [np.array(ck["meta"][k],dtype="f4") for k in ("mu","sd")]
    score(data,predict(model,data,mu,sd,a.device,1024),a.out)
