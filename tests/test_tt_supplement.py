"""Offline check that TT opponent supplementation respects strict event time."""
import csv
import gzip
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch

from data_processing.rating_history import build_proxy,ensure_tables
from data_processing.regular_blitz import tt_supplement

class TTSupplementTests(unittest.TestCase):
    def test_fetches_only_until_all_target_starts_have_a_lagged_rating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dbpath=root/"idx.sqlite"; events=root/"events.csv"
            db=sqlite3.connect(dbpath)
            db.executescript("""
            CREATE TABLE games(g INTEGER PRIMARY KEY,wn TEXT,bn TEXT,start INT,finish INT,base INT,inc INT,
              yw INT,jw INT,jb INT,hw INT,hb INT,rated INT,tour TEXT,bad TEXT,conflict INT DEFAULT 0);
            CREATE TABLE owners(pid INT,g INT,side INT,PRIMARY KEY(pid,g));
            CREATE TABLE spans(pid INT PRIMARY KEY,lo TEXT,hi TEXT);
            CREATE TABLE players(pid INTEGER PRIMARY KEY,username TEXT,alias TEXT,player_uuid TEXT,
              original_username TEXT,canonical_username TEXT,source_event TEXT,cohort_batch TEXT,
              is_core_player INT,download_status TEXT,first_available_month TEXT,last_available_month TEXT,
              completed_month_count INT,failed_month_count INT,created_at TEXT,updated_at TEXT);
            """)
            ensure_tables(db)
            start=int(datetime(2025,11,18,12,tzinfo=timezone.utc).timestamp())
            db.execute("INSERT INTO players(pid,username,alias,is_core_player) VALUES (1,'core','core',1)")
            db.execute("INSERT INTO spans VALUES (1,'2024-01','2026-01')")
            db.execute("INSERT INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0)",
                (101,"core","external",start,start+200,180,0,0,2000,2200,2000,2200,1,
                 "https://api.chess.com/pub/tournament/titled-tuesday-123",""))
            db.execute("INSERT INTO owners VALUES (1,101,0)")
            db.execute("INSERT INTO rating_history VALUES (1,90,0, start-1000,2000,1,'candidate_archive')".replace("start-1000",str(start-1000)))
            db.commit(); db.close()
            events.write_text("g,eid,split\n101,123,valid\n",encoding="utf-8")
            pregame={"rules":"chess","time_class":"blitz","rated":True,"end_time":start-300,
                "url":"https://www.chess.com/game/live/100","white":{"username":"external","rating":2200},
                "black":{"username":"other","rating":2100},
                "pgn":"[UTCDate \"2025.11.18\"]\n[UTCTime \"11:00:00\"]\n"}
            target={"rules":"chess","time_class":"blitz","rated":True,"end_time":start+200,
                "url":"https://www.chess.com/game/live/101","white":{"username":"external","rating":2202},
                "black":{"username":"core","rating":1998},
                "pgn":"[UTCDate \"2025.11.18\"]\n[UTCTime \"12:00:00\"]\n"}
            calls=[]
            def fake_get(path):
                calls.append(path)
                if path=="player/external": return {"player_id":2,"username":"external"}
                if path=="player/external/games/archives": return {"archives":[
                    "https://api.chess.com/pub/player/external/games/2025/11",
                    "https://api.chess.com/pub/player/external/games/2025/10"]}
                if path.endswith("/2025/11"): return {"games":[target]}
                if path.endswith("/2025/10"): return {"games":[pregame]}
                raise AssertionError(path)
            with patch.object(tt_supplement.collect,"get",fake_get):
                result=tt_supplement.supplement(dbpath,events,root/"raw")
            self.assertEqual(result["covered"],1)
            self.assertEqual(calls.count("player/external/games/2025/11"),1)
            self.assertEqual(calls.count("player/external/games/2025/10"),1)
            cached=json.loads(gzip.decompress((root/"raw"/"2"/"2025-10.json.gz").read_bytes()))
            self.assertEqual(cached["schema"],"compact_game_v2")
            self.assertNotIn("pgn",cached["games"][0])
            self.assertNotIn("fen",cached["games"][0])
            build_proxy(dbpath,"lagged_both_v1","2025-11-01T00:00:00Z","2026-01-01T00:00:00Z")
            db=sqlite3.connect(dbpath)
            row=db.execute("SELECT me,opp,self_source_end,opp_source_g,opp_source_end FROM pre "
                "WHERE g=101 AND pid=1 AND policy='lagged_both_v1'").fetchone()
            self.assertEqual(row[0:2],(2000,2200))
            self.assertLess(row[2],start); self.assertLess(row[4],start)
            self.assertEqual(row[3],100)
            db.close()

if __name__=="__main__": unittest.main()
