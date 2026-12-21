"""Synthetic checks for feature/label separation and dual-view TT packing."""
import csv
import shutil
import sqlite3
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import pandas as pd

from data_processing.titled_tuesday.tt2026_events import ensure_tables
from data_processing.titled_tuesday.tt2026_pack import build_outputs,build_target_master,verify_dataset

class TT2026PackTests(unittest.TestCase):
    def make_db(self,path,target_result=0,target_jw=2100,target_jb=1800):
        db=sqlite3.connect(path)
        db.executescript("""
        CREATE TABLE games(g INTEGER PRIMARY KEY,wn TEXT,bn TEXT,start INT,finish INT,base INT,inc INT,
          yw INT,jw INT,jb INT,hw INT,hb INT,rated INT,tour TEXT,bad TEXT,conflict INT DEFAULT 0);
        CREATE TABLE owners(pid INT,g INT,side INT,PRIMARY KEY(pid,g)) WITHOUT ROWID;
        CREATE TABLE spans(pid INT PRIMARY KEY,lo TEXT,hi TEXT);
        CREATE TABLE players(pid INT PRIMARY KEY,username TEXT,alias TEXT,original_username TEXT,
          canonical_username TEXT,is_core_player INT);
        CREATE TABLE gaps(pid INT,ym TEXT,reason TEXT,PRIMARY KEY(pid,ym));
        CREATE TABLE blocked(g INT PRIMARY KEY,reason TEXT);
        CREATE TABLE events(g INT PRIMARY KEY,eid INT,split TEXT);
        CREATE TABLE pre(g INT,pid INT,me INT,opp INT,self_source_g INT,self_source_end INT,
          opp_source_g INT,opp_source_end INT,policy TEXT,PRIMARY KEY(g,pid,policy)) WITHOUT ROWID;
        """)
        ensure_tables(db)
        db.execute("INSERT INTO players VALUES (1,'one','one','one','one',1)")
        db.execute("INSERT INTO players VALUES (2,'two','two','two','two',1)")
        db.execute("INSERT INTO spans VALUES (1,'2025-12','2027-01')")
        db.execute("INSERT INTO spans VALUES (2,'2025-12','2027-01')")
        base=int(datetime(2025,12,28,12,tzinfo=timezone.utc).timestamp())
        for gid in range(1,17):
            start=base+(gid-1)*600; finish=start+300
            yw=(gid-1)%3
            db.execute("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                (gid,'one','two',start,finish,300,0,yw,2000+gid,1900+gid,2000+gid,1900+gid,1,'',''))
            db.execute("INSERT INTO owners VALUES (1,?,0)",(gid,))
            db.execute("INSERT INTO owners VALUES (2,?,1)",(gid,))
        target_start=int(datetime(2026,1,6,16,tzinfo=timezone.utc).timestamp())
        target_finish=target_start+300
        tour="https://api.chess.com/pub/tournament/titled-tuesday-blitz-january-06-2026-1234567"
        db.execute("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
            (17,'one','two',target_start,target_finish,300,0,target_result,target_jw,target_jb,2000,1900,1,tour,''))
        db.execute("INSERT INTO owners VALUES (1,17,0)"); db.execute("INSERT INTO owners VALUES (2,17,1)")
        source_end=base+15*600+300
        for pid,me,opp in ((1,2016,1916),(2,1916,2016)):
            db.execute("INSERT INTO pre VALUES (?,?,?,?,?,?,?,?,?)",
                (17,pid,me,opp,16,source_end,16,source_end,"lagged_both_v1"))
        db.execute("""INSERT INTO tt_events
          (event_id,event_date,slug,source_url,split,api_status,finish_time,rules,time_class,time_control,
           registered_players,total_rounds,rounds_seen,groups_seen,raw_game_count,unique_game_count,
           duplicate_game_count,validation_status,error,fetched_at)
          VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
          (1234567,'2026-01-06','titled-tuesday-blitz-january-06-2026-1234567',
           'https://www.chess.com/tournament/live/titled-tuesday-blitz-january-06-2026-1234567',
           'test','finished',target_finish,'chess','blitz','300+0',2,11,11,1,1,1,0,'verified',None,
           datetime.now(timezone.utc).isoformat()))
        db.execute("INSERT INTO tt_games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (17,1234567,1,1,'https://www.chess.com/game/live/17','one','two','300+0','blitz','chess',
             tour,target_start,target_finish,'group_api'))
        db.commit(); db.close()

    def test_dual_views_are_feature_only_and_target_result_invariant(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); db1=root/"first.sqlite"; db2=root/"second.sqlite"
            self.make_db(db1)
            catalog=root/"events.csv"
            catalog.write_text("event_id,event_date,split,source_url\n"
                "1234567,2026-01-06,test,https://www.chess.com/tournament/live/titled-tuesday-blitz-january-06-2026-1234567\n",
                encoding="utf-8")
            out1=root/"out1"; targets,labels,event_file=build_target_master(db1,catalog,out1)
            build_outputs(db1,event_file,out1,targets,labels)
            quality=verify_dataset(out1)
            self.assertEqual(quality["views"],2)
            self.assertEqual(quality["target_games"],1)
            features1=np.fromfile(out1/"samples"/"test.bin",dtype="<f4").reshape(-1,16,7)
            self.assertEqual(features1.shape,(2,16,7))
            self.assertTrue(np.all(features1[:,15,2:5]==0))
            self.assertAlmostEqual(float(features1[0,15,0]),-float(features1[1,15,0]))
            labels1=pd.read_parquet(out1/"labels"/"sample_labels.parquet").sort_values("perspective")
            shutil.copy2(db1,db2)
            db=sqlite3.connect(db2); db.execute("UPDATE games SET yw=2,jw=2999,jb=1000 WHERE g=17"); db.commit(); db.close()
            out2=root/"out2"; targets2,labels2,event_file2=build_target_master(db2,catalog,out2)
            build_outputs(db2,event_file2,out2,targets2,labels2)
            features2=np.fromfile(out2/"samples"/"test.bin",dtype="<f4").reshape(-1,16,7)
            self.assertTrue(np.array_equal(features1,features2))
            labels2=pd.read_parquet(out2/"labels"/"sample_labels.parquet").sort_values("perspective")
            self.assertNotEqual(labels1.label_wdl.tolist(),labels2.label_wdl.tolist())

if __name__=="__main__": unittest.main()
