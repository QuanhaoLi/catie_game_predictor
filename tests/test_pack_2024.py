"""Existing 2024 data must be eligible for development and final training."""
import argparse
import sqlite3
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path

from data_processing.pack import pack,readbin

class Existing2024TargetsTests(unittest.TestCase):
    def test_development_and_final_training_include_2024_target_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dbpath=root/"games.sqlite"
            db=sqlite3.connect(dbpath)
            db.executescript("""
            CREATE TABLE games(g INTEGER PRIMARY KEY,wn TEXT,bn TEXT,start INT,finish INT,base INT,inc INT,
              yw INT,jw INT,jb INT,hw INT,hb INT,rated INT,tour TEXT,bad TEXT,conflict INT DEFAULT 0);
            CREATE TABLE owners(pid INT,g INT,side INT,PRIMARY KEY(pid,g)) WITHOUT ROWID;
            CREATE TABLE spans(pid INT PRIMARY KEY,lo TEXT,hi TEXT);
            CREATE TABLE players(pid INT PRIMARY KEY,username TEXT,alias TEXT,is_core_player INT);
            CREATE TABLE gaps(pid INT,ym TEXT,reason TEXT,PRIMARY KEY(pid,ym));
            CREATE TABLE blocked(g INT PRIMARY KEY,reason TEXT);
            CREATE TABLE events(g INT PRIMARY KEY,eid INT,split TEXT);
            CREATE TABLE pre(g INT,pid INT,me INT,opp INT,self_source_g INT,self_source_end INT,
              opp_source_g INT,opp_source_end INT,policy TEXT,PRIMARY KEY(g,pid,policy)) WITHOUT ROWID;
            """)
            start=int(datetime(2024,12,31,22,30,tzinfo=timezone.utc).timestamp())
            db.execute("INSERT INTO players VALUES (1,'one','one',1)")
            db.execute("INSERT INTO spans VALUES (1,'2024-01','2026-01')")
            for gid in range(1,17):
                t=start+(gid-1)*120; end=t+60
                db.execute("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                    (gid,"one","two",t,end,180,0,0,1800,1900,1800,1900,1,"",""))
                db.execute("INSERT INTO owners VALUES (1,?,0)",(gid,))
            target_start=db.execute("SELECT start FROM games WHERE g=16").fetchone()[0]
            target_finish=db.execute("SELECT finish FROM games WHERE g=16").fetchone()[0]
            db.execute("INSERT INTO pre VALUES (?,?,?,?,?,?,?,?,?)",
                (16,1,1800,1900,15,target_start-60,16,target_finish,"mixed_rating_proxy_v1"))
            db.commit(); db.close()
            for name,target_split in (("development","development"),("final","full2024_2025")):
                out=root/name
                pack(argparse.Namespace(db=str(dbpath),out=out,pre=None,events=None,blocked=None,
                    rating_policy="mixed_rating_proxy_v1",target_split=target_split))
                data=readbin(out/"train.bin")
                self.assertEqual(len(data),1)
                self.assertEqual(int(data[0]["g"]),16)
                year=datetime.fromtimestamp(int(data[0]["t"]),timezone.utc).year
                self.assertEqual(year,2024)

if __name__=="__main__": unittest.main()
