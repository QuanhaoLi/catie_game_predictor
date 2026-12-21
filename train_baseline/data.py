"""Verify T0U sources and make a reusable four-column memmap cache for B4-B7."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from data_processing.pack import readbin

ROOT=Path(__file__).resolve().parents[1]
TRAIN=Path("datasets/blitz_wdl_v2/development/train/train.bin")
VALID=Path("datasets/blitz_wdl_v2/development/validation_titled_tuesday/valid.bin")
T0U_META=Path("runs/ablation_seed42/T0U/meta.json")
TRANSFER_MANIFEST=Path("datasets/blitz_wdl_v2/transfer_manifest_catadragon_20261220.json")
ABLATION_FINGERPRINTS=Path("reports/ablation_seed42/input_fingerprints.json")
OUT=Path("runs/baselines_seed42/features")
COLUMNS=(0,1,5,6)
FEATURE_NAMES=("diff","mean","base","inc")
CHUNK=65536


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def extract_current_features(records):
    """Extract only token 16, keeping its four raw continuous fields."""
    q=records["x"][:,15,:]
    if q[:,2:5].any(): raise ValueError("current-game result is not zero-masked")
    return q[:,COLUMNS].copy()


def _verified_sources():
    train_hash=sha256(TRAIN); valid_hash=sha256(VALID)
    transfer=json.loads(TRANSFER_MANIFEST.read_text())
    expected_train=transfer["files"]["development_train"]["source_sha256"]
    expected_valid=transfer["files"]["development_tt_validation"]["source_sha256"]
    if (train_hash,valid_hash)!=(expected_train,expected_valid):
        raise ValueError("T0U source binaries do not match the A transfer manifest")
    fingerprints=json.loads(ABLATION_FINGERPRINTS.read_text())
    if fingerprints.get(str(TRAIN))!=train_hash or fingerprints.get(str(VALID))!=valid_hash:
        raise ValueError("T0U source binaries do not match the ablation fingerprints")
    t0u=json.loads(T0U_META.read_text())
    if (t0u.get("model_id")!="T0U" or t0u.get("history_length")!=0
        or t0u.get("seed")!=42 or t0u.get("N")!=5078912
        or t0u.get("train_sha256")!=train_hash or t0u.get("valid_sha256")!=valid_hash):
        raise ValueError("T0U metadata does not match the declared input binaries")
    return train_hash,valid_hash,t0u


def _cache_matches(train_hash,valid_hash):
    path=OUT/"feature_manifest.json"
    if not path.is_file(): return False
    try: manifest=json.loads(path.read_text())
    except (OSError,ValueError): return False
    expected={"train_sha256":train_hash,"valid_sha256":valid_hash,
        "train_views":5078912,"validation_views":8993,"feature_columns":list(COLUMNS)}
    if any(manifest.get(k)!=v for k,v in expected.items()): return False
    shapes={"train_X.npy":(5078912,4),"train_y.npy":(5078912,),
        "valid_X.npy":(8993,4),"valid_y.npy":(8993,),"valid_weight.npy":(8993,)}
    for name,shape in shapes.items():
        file=OUT/name
        if not file.is_file(): return False
        if np.load(file,mmap_mode="r").shape!=shape: return False
    return True


def _open_partial(name,shape,dtype):
    path=OUT/(name+".partial.npy")
    if path.exists(): path.unlink()
    return path,np.lib.format.open_memmap(path,mode="w+",dtype=dtype,shape=shape)


def _extract(source_path,x_name,y_name,expected_rows):
    data=readbin(source_path)
    if len(data)!=expected_rows: raise ValueError(f"unexpected source row count: {source_path}")
    x_partial,xout=_open_partial(x_name,(len(data),4),"<f4")
    y_partial,yout=_open_partial(y_name,(len(data),),"u1")
    try:
        for start in range(0,len(data),CHUNK):
            end=min(len(data),start+CHUNK)
            rows=data[start:end]
            full=rows["x"]
            q=full[:,15,:]
            if not np.isfinite(full).all(): raise ValueError("non-finite source feature")
            if not np.array_equal(q[:,1]+q[:,0]*.5,rows["r"]):
                raise ValueError("current self-rating does not match T0U source record")
            labels=rows["y"]
            if not np.isin(labels,[0,1,2]).all(): raise ValueError("invalid WDL label")
            xout[start:end]=extract_current_features(rows)
            yout[start:end]=labels.astype("u1")
        xout.flush(); yout.flush()
    finally:
        del xout,yout
    os.replace(x_partial,OUT/x_name)
    os.replace(y_partial,OUT/y_name)


def prepare():
    train_hash,valid_hash,t0u=_verified_sources()
    OUT.mkdir(parents=True,exist_ok=True)
    train=readbin(TRAIN); valid=readbin(VALID)
    if len(train)!=5078912 or len(valid)!=8993 or len(np.unique(valid["g"]))!=7724:
        raise ValueError("expected 5,078,912 train views and 7,724 games/8,993 validation views")
    train_games=np.unique(train["g"]); valid_games=np.unique(valid["g"])
    if np.intersect1d(train_games,valid_games).size:
        raise ValueError("training and validation target game IDs overlap")
    keys=np.rec.fromarrays((valid["g"],valid["side"]))
    if np.unique(keys).size!=len(valid): raise ValueError("duplicate validation (g,side) key")
    _,view_inverse,view_counts=np.unique(valid["g"],return_inverse=True,return_counts=True)
    singles=int((view_counts==1).sum()); doubles=int((view_counts==2).sum())
    if singles!=6455 or doubles!=1269:
        raise ValueError(f"unexpected validation coverage: single={singles}, dual={doubles}")
    if not _cache_matches(train_hash,valid_hash):
        _extract(TRAIN,"train_X.npy","train_y.npy",5078912)
        _extract(VALID,"valid_X.npy","valid_y.npy",8993)
        weights=np.reciprocal(view_counts[view_inverse].astype(np.float32))
        if not np.isclose(weights.sum(),7724.0): raise ValueError("bad game-equal validation weights")
        temp=OUT/"valid_weight.partial.npy"
        if temp.exists(): temp.unlink()
        tmp=np.lib.format.open_memmap(temp,mode="w+",dtype="<f4",shape=(len(valid),))
        tmp[:]=weights; tmp.flush(); del tmp
        os.replace(temp,OUT/"valid_weight.npy")
    manifest={"dataset":"blitz_wdl_v2/development","seed":42,
        "train_path":str(TRAIN),"validation_path":str(VALID),
        "train_sha256":train_hash,"valid_sha256":valid_hash,
        "train_views":len(train),"train_unique_games":len(train_games),
        "validation_views":len(valid),"validation_unique_games":len(valid_games),
        "validation_single_view_games":singles,"validation_dual_view_games":doubles,
        "train_validation_target_game_overlap":0,"feature_columns":list(COLUMNS),
        "feature_names":list(FEATURE_NAMES),"target_result_mask_verified":True,
        "training_sample_weights":"all ones",
        "validation_sample_weights":"1 / views_per_game",
        "b7_standardization":{"source_model":"T0U","mu":t0u["mu"],"sd":t0u["sd"],
                              "fit_source":"development/train only"}}
    (OUT/"feature_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(manifest,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("prepare",))
    args=parser.parse_args()
    prepare()


if __name__=="__main__": main()
