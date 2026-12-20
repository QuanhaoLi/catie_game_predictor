"""Build deterministic game-level subset indexes without copying the base pack."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from data_processing.pack import readbin

SCALES=(100_000,250_000,500_000,1_000_000,2_500_000,5_000_000)

def build(data_path,out,seed=42,sizes=SCALES):
    data=readbin(data_path)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    game_ids=np.unique(data["g"])
    keys=np.empty(len(game_ids),dtype=[("h0","<u8"),("h1","<u8"),("h2","<u8"),
                                        ("h3","<u8"),("g","<i8")])
    for i,g in enumerate(game_ids):
        digest=hashlib.sha256(f"{seed}|{int(g)}".encode()).digest()
        keys[i]=(int.from_bytes(digest[0:8],"big"),int.from_bytes(digest[8:16],"big"),
                 int.from_bytes(digest[16:24],"big"),int.from_bytes(digest[24:32],"big"),int(g))
    order=np.argsort(keys,order=("h0","h1","h2","h3","g"),kind="stable")
    ordered=game_ids[order]
    meta={"seed":seed,"base_pack":str(data_path),"unique_games":len(game_ids),"views":len(data),"subsets":{}}
    for n in sizes:
        if n>len(ordered):
            meta["subsets"][str(n)]={"status":"unavailable","reason":"not enough unique games"}
            continue
        chosen=np.sort(ordered[:n])
        record_games=data["g"]
        positions=np.searchsorted(chosen,record_games)
        matched=positions<len(chosen)
        matched[matched]=chosen[positions[matched]]==record_games[matched]
        idx=np.flatnonzero(matched)
        path=out/(f"s{n}.npy")
        np.save(path,idx,allow_pickle=False)
        ids=np.unique(data["g"][idx])
        meta["subsets"][str(n)]={"status":"ready","index_file":path.name,
                                  "unique_games":len(ids),"views":len(idx)}
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print(meta)
    return meta

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data")
    p.add_argument("out",type=Path)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    build(a.data,a.out,a.seed)
