"""Count records, effective weights and per-rating coverage before training."""
import argparse
import numpy as np
from data_processing.pack import readbin
from models.weighting import MODES,weights

def audit(path):
    data = readbin(path)
    r = data["r"].astype(float)
    g = data["g"].copy()
    side = data["side"].copy()
    y = data["y"].copy()
    if not np.isin(side,[0,1]).all() or not np.isin(y,[0,1,2]).all():
        raise ValueError("bad side or label")
    if len(np.unique(2*g+side))!=len(data):
        raise ValueError("duplicate (game,side)")
    unique = len(np.unique(g))
    print(path,"views",len(data),"games",unique,"pairs",len(data)-unique,
          "people",len(np.unique(data["pid"])),"high",int((r>=2300).sum()))
    for mode in MODES:
        w = weights(r,mode)
        if w.sum()==0:
            print(mode,"EMPTY")
            continue
        print(mode,"active",int((w>0).sum()),"ESS",round(w.sum()**2/(w@w)))
        print("low high N players W D L weight_fraction")
        edges = (0,1000,1500,2000,2300,2500,2700,2900,3100,10000)
        for lo,hi in zip(edges,edges[1:]):
            j = (r>=lo)&(r<hi)
            print(lo,hi,int(j.sum()),len(np.unique(data["pid"][j])),
                  *np.bincount(y[j],minlength=3),round(w[j].sum()/w.sum(),6))
    return np.unique(g)

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("paths",nargs="+")
    a = p.parse_args()
    prior = np.array([],dtype=np.int64)
    for path in a.paths:
        ids = audit(path)
        if len(np.intersect1d(prior,ids)):
            raise ValueError("overlapping targets in different splits")
        prior = np.union1d(prior,ids)
