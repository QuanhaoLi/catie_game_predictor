"""Load and verify the frozen TT2026 test split for model evaluation."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()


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
        if partial:required=required+("partial_snapshot.json",)
        files=manifest.get("files",{})
        for rel in required:
            if rel not in files:raise ValueError("required file missing from manifest: "+rel)
            info=files[rel];path=root/rel
            if not path.is_file() or path.stat().st_size!=info["bytes"] or sha256(path)!=info["sha256"]:
                raise ValueError("dataset manifest mismatch: "+rel)
        if partial:
            audit=json.loads((root/"partial_snapshot.json").read_text())
            if audit.get("status")!="partial_snapshot_not_final":
                raise ValueError("partial snapshot provenance marker is missing")

    index=pd.read_parquet(root/"metadata/sample_index.parquet")
    labels=pd.read_parquet(root/"labels/sample_labels.parquet")
    if index.sample_id.duplicated().any() or labels.sample_id.duplicated().any():
        raise ValueError("duplicate sample_id in TT2026 index or labels")
    if set(index.sample_id)!=set(labels.sample_id):
        raise ValueError("feature/label sample IDs differ")
    joined=index.merge(labels,on="sample_id",suffixes=("_idx","_label"),validate="one_to_one")
    for field in ("game_id","target_player_id","perspective"):
        if not np.array_equal(joined[field+"_idx"],joined[field+"_label"]):
            raise ValueError("sample/label identity mismatch: "+field)
    test=joined.loc[joined.split=="test"].sort_values("view_index").reset_index(drop=True)
    if test.empty:raise ValueError("no eligible TT2026 test views in this snapshot")
    if test.view_index.tolist()!=list(range(len(test))):raise ValueError("non-contiguous test view indices")
    if not (test.rating_policy=="lagged_both_v1").all():raise ValueError("wrong test rating policy")
    if not (test.data_version=="tt2026_v1").all():raise ValueError("wrong test data version")
    if not test.label_wdl.isin([0,1,2]).all():raise ValueError("invalid test labels")
    if set(test.history_game_ids.map(len))!={15}:raise ValueError("test view lacks 15 prior games")

    feature_path=root/"samples/test.bin"
    expected=len(test)*16*7*4
    if feature_path.stat().st_size!=expected:raise ValueError("test feature byte count mismatch")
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
    if not count.isin([1,2]).all():raise ValueError("test game has more than two views")
    paired=pd.DataFrame({"g":games,"eid":events,"t":times,"yw":y_white,"side":side}).groupby("g")
    if (paired.eid.nunique()!=1).any() or (paired.t.nunique()!=1).any() or (paired.yw.nunique()!=1).any():
        raise ValueError("paired views disagree on event, time, or label")
    if (count==2).any():
        dual=pd.DataFrame({"g":games,"side":side}).groupby("g").side
        if not dual.apply(lambda s:len(s)==2 and set(s)=={0,1}).loc[count==2].all():
            raise ValueError("dual-view test game lacks one view per color")
    target_master=pd.read_parquet(root/"metadata/games.parquet")
    test_targets=int(target_master.loc[target_master.split=="test","game_id"].nunique())
    usable_games=int(np.unique(games).size)
    if usable_games>test_targets:raise ValueError("usable test views exceed target master")
    return {"root":root,"manifest":manifest,"partial":partial,"index":test,
        "x":x,"sample_id":test.sample_id.to_numpy(),"games":games,"events":events,
        "times":times,"side":side,"y_white":y_white,"view_counts":count,
        "test_target_games":test_targets,"zero_view_games":test_targets-usable_games}
