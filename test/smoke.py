"""Offline test with made-up accounts. No network access."""
import gzip,json,subprocess,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from data_processing.collect import digest
from data_processing.pack import readbin
from train.fit import weights,MODES
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def run(module,*args):
    subprocess.run([sys.executable,"-m",module,*map(str,args)],check=True,cwd=ROOT)

def fake(g,ym,i):
    start = datetime.fromisoformat(ym+"-01T12:00:00+00:00").timestamp()+i*600
    dt = datetime.fromtimestamp(start,timezone.utc)
    result,w,b = [("1-0","win","resigned"),("1/2-1/2","agreed","agreed"),
                  ("0-1","checkmated","win")][i%3]
    headers = dict(White="One",Black="Two",WhiteElo="2400",BlackElo="2200",
                   UTCDate=dt.strftime("%Y.%m.%d"),UTCTime=dt.strftime("%H:%M:%S"),Result=result)
    return dict(rules="chess",time_class="blitz",time_control="300",end_time=int(start)+240,
                url="https://www.chess.com/game/live/"+str(g), rated=True,
                white=dict(username="one",rating=2401,result=w),
                black=dict(username="two",rating=2199,result=b),
                pgn="\n".join(f'[{k} "{v}"]' for k,v in headers.items()))

def check(root):
    for pid,user in enumerate(["one","two"],1):
        home=root/"raw"/str(pid)
        home.mkdir(parents=True)
        info = dict(pid=pid,username=user,alias=user,lo="2024-01",hi="2026-01",months={})
        for month,first,count in (("2024-12",1,15),("2025-01",16,32),("2025-03",48,20),
                                  ("2025-11",68,18)):
            games = [fake(first+i,month,i) for i in range(count)]
            games.append(dict(games[0],time_class="bullet"))
            games.append(games[0])
            b=gzip.compress(json.dumps({"games":games[::-1]}).encode())
            (home/(month+".json.gz")).write_bytes(b)
            info["months"][month]=dict(sha256=digest(b),games=len(games))
        info["months"]["2025-02"]={"error":"synthetic gap"}
        (home/"index.json").write_text(json.dumps(info))
    db=root/"idx.db"
    run("data_processing.index_games",root/"raw",db)
    events=root/"events.csv"
    events.write_text("g,eid,split\n"+"".join(f"{i},800,valid\n" for i in range(68,86)))
    run("data_processing.pack",db,root/"core","--verified-headers")
    run("data_processing.pack",db,root/"eval","--verified-headers","--events",events)
    train,valid = root/"core"/"train.bin",root/"eval"/"valid.bin"
    tr,va=readbin(train),readbin(valid)
    assert len(tr)==74 and len(va)==36
    assert list(tr[0]["hist"])==list(range(1,16))
    assert 48 not in tr["g"] and 62 not in tr["g"] and 63 in tr["g"]
    assert not tr["x"][:,15,2:5].any()
    assert tr["y"][0]==0 and tr["y"][37]==2
    assert tr["r"][0]==2400 and tr["r"][37]==2200
    assert np.allclose(weights(np.array([2299,2300]),"cut2300"),[0,1])
    assert np.allclose(weights(np.array([1500,2000,2500]),"exp"),[.5,1,2])
    run("data_processing.audit",train,valid)
    inits=set()
    for mode in MODES:
        out=root/mode
        run("train.fit",mode,train,out,"--valid",valid,"--device","cpu","--batch",16,"--epochs",1)
        run("test.score",out/"model.pt",valid,out/"scores","--device","cpu")
        meta=json.loads((out/"meta.json").read_text())
        inits.add(meta["init"])
        assert meta["active"]==(37 if mode=="cut2300" else 74)
        table=pd.read_parquet(out/"scores"/"games.parquet")
        expected=json.loads((out/"choice.json").read_text())["valid_ll"]
        assert (table.views==2).all() and np.isclose(table.ll.mean(),expected,atol=1e-6)
    assert len(inits)==1
    print("PASS: 4 modes, identical initialization, gaps, windows, views and scoring")

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as d:
        check(Path(d))
