"""Offline test with made-up accounts. No network access."""
import gzip,json,shutil,sqlite3,subprocess,sys,tempfile
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from data_processing.collect import digest
from data_processing.pack import readbin
from train_transformer.T_P_model.fit import weights,MODES
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]

def run(module,*args):
    subprocess.run([sys.executable,"-m",module,*map(str,args)],check=True,cwd=ROOT)

def fake(g,ym,i):
    day = "03" if ym=="2025-03" else "01"
    start = datetime.fromisoformat(ym+"-"+day+"T12:00:00+00:00").timestamp()+i*600
    dt = datetime.fromtimestamp(start,timezone.utc)
    delta = g%5
    result,w,b = [("1-0","win","resigned"),("1/2-1/2","agreed","agreed"),
                  ("0-1","checkmated","win")][i%3]
    headers = dict(White="One",Black="Two",WhiteElo="2400",BlackElo="2200",
                   UTCDate=dt.strftime("%Y.%m.%d"),UTCTime=dt.strftime("%H:%M:%S"),Result=result)
    return dict(rules="chess",time_class="blitz",time_control="300",end_time=int(start)+240,
                url="https://www.chess.com/game/live/"+str(g), rated=True,
                white=dict(username="one",rating=2400+delta,result=w),
                black=dict(username="two",rating=2200-delta,result=b),
                pgn="\n".join(f'[{k} "{v}"]' for k,v in headers.items()))

def spec(g):
    if g<=15: return "2024-12",1,g-1
    if g<=47: return "2025-01",16,g-16
    if g<=67: return "2025-03",48,g-48
    return "2025-11",68,g-68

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
    run("data_processing.index_games",root/"raw",db,"--append")
    checkdb=sqlite3.connect(db)
    assert checkdb.execute("SELECT count(*) FROM spans").fetchone()[0]==2
    assert checkdb.execute("SELECT count(*) FROM players").fetchone()[0]==2
    assert checkdb.execute("SELECT count(*) FROM games").fetchone()[0]==85
    assert checkdb.execute("SELECT count(*) FROM owners").fetchone()[0]==170
    checkdb.close()
    run("data_processing.rating_history","build-history",db)
    run("data_processing.rating_history","build-proxy",db,
        "--policy","mixed_rating_proxy_v1","--start","2025-01-01T00:00:00Z",
        "--end","2026-01-01T00:00:00Z")
    run("data_processing.rating_history","build-proxy",db,
        "--policy","lagged_both_v1","--start","2025-11-01T00:00:00Z",
        "--end","2026-01-01T00:00:00Z")
    events=root/"events.csv"
    events.write_text("g,eid,split\n"+"".join(f"{i},800,valid\n" for i in range(68,86)))
    run("data_processing.pack",db,root/"core","--rating-policy","mixed_rating_proxy_v1",
        "--target-split","train")
    run("data_processing.pack",db,root/"eval","--rating-policy","lagged_both_v1",
        "--events",events)
    train,valid = root/"core"/"train.bin",root/"eval"/"valid.bin"
    tr,va=readbin(train),readbin(valid)
    assert len(tr)==74 and len(va)==36
    assert list(tr[0]["hist"])==list(range(1,16))
    assert 48 not in tr["g"] and 62 not in tr["g"] and 63 in tr["g"]
    assert not tr["x"][:,15,2:5].any()
    assert tr["y"][0]==0 and tr["y"][37]==2
    assert tr["r"][0]==2400 and tr["r"][37]==2200
    assert np.allclose(tr[0]["x"][0,:2],[202,2300])
    assert np.allclose(tr[0]["x"][15,:2],[201,2299.5])
    assert np.allclose(tr[37]["x"][15,:2],[-201,2300.5])
    assert np.allclose(va[0]["x"][15,:2],[204,2300])
    assert np.allclose(va[18]["x"][15,:2],[-204,2300])
    checkdb=sqlite3.connect(db)
    pre=checkdb.execute("SELECT me,opp,self_source_g,self_source_end,opp_source_g,opp_source_end "
                        "FROM pre WHERE g=16 AND pid=1 AND policy='mixed_rating_proxy_v1'").fetchone()
    target=checkdb.execute("SELECT start,finish FROM games WHERE g=16").fetchone()
    assert pre[0:3]==(2400,2199,15) and pre[4:6]==(16,target[1]) and pre[3]<target[0]
    checkdb.close()

    # Target player's post-game rating and label may change, but that target's X must not.
    mutdb=root/"mut.db"
    shutil.copy2(db,mutdb)
    checkdb=sqlite3.connect(mutdb)
    checkdb.execute("UPDATE games SET jw=2410,yw=2 WHERE g=16")
    checkdb.commit(); checkdb.close()
    mutout=root/"mutpack"
    run("data_processing.pack",mutdb,mutout,"--rating-policy","mixed_rating_proxy_v1","--target-split","train")
    mutated=readbin(mutout/"train.bin")
    assert np.array_equal(tr[0]["x"],mutated[0]["x"])
    assert tr[0]["y"]!=mutated[0]["y"]

    # A proxy sourced after target start is rejected by the packer.
    futuredb=root/"future.db"
    shutil.copy2(db,futuredb)
    checkdb=sqlite3.connect(futuredb)
    checkdb.execute("UPDATE pre SET self_source_end=? WHERE g=16 AND pid=1 AND policy='mixed_rating_proxy_v1'",
                    (target[1]+1,))
    checkdb.commit(); checkdb.close()
    rejected=subprocess.run([sys.executable,"-m","data_processing.pack",str(futuredb),
        str(root/"futurepack"),"--rating-policy","mixed_rating_proxy_v1","--target-split","train"],
        cwd=ROOT,capture_output=True,text=True)
    assert rejected.returncode!=0 and "self proxy leaks target" in rejected.stderr
    assert np.allclose(weights(np.array([2299,2300]),"cut2300"),[0,1])
    assert np.allclose(weights(np.array([1500,2000,2500]),"exp"),[.5,1,2])
    run("data_processing.audit",train,valid)
    inits=set()
    for mode in MODES:
        out=root/mode
        run("train_transformer.T_P_model.fit",mode,train,out,"--valid",valid,"--device","cpu","--batch",16,"--epochs",1)
        run("evaluation.score",out/"model.pt",valid,out/"scores","--device","cpu")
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
