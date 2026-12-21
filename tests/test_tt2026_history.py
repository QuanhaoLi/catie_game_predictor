"""Offline tests for stable-ID month dedup and one-month history backfill."""
import csv
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from data_processing.titled_tuesday.tt2026_events import ensure_tables
from data_processing.titled_tuesday.tt2026_history import _queue_rosters,plan_backfill_queue,plan_initial_queue

class TT2026HistoryQueueTests(unittest.TestCase):
    def make_catalog_db(self,path):
        db=sqlite3.connect(path); ensure_tables(db)
        for eid,date in ((1,"2026-01-06"),(2,"2026-03-03")):
            db.execute("""INSERT INTO tt_events(event_id,event_date,slug,source_url,split,
                validation_status) VALUES (?,?,?,?,?,?)""",
                (eid,date,f"tt-{eid}",f"https://www.chess.com/tournament/live/tt-{eid}","test","verified"))
        db.execute("INSERT INTO tt_games(game_id,event_id,round_number,group_number,white_username,black_username) VALUES (?,?,?,?,?,?)",
            (101,1,1,1,"one","ext"))
        db.execute("INSERT INTO tt_games(game_id,event_id,round_number,group_number,white_username,black_username) VALUES (?,?,?,?,?,?)",
            (102,2,1,1,"one-old","ext"))
        db.execute("""CREATE TABLE players(pid INT PRIMARY KEY,username TEXT,alias TEXT,
            original_username TEXT,canonical_username TEXT,is_core_player INT)""")
        db.execute("INSERT INTO players VALUES (1,'one','one-old','one','one',1)")
        db.executemany("INSERT INTO tt_player_identities VALUES (?,?,?,?,?,?,?,?)",[
            ("one",1,"one","core","resolved",None,"core_index","now"),
            ("one-old",1,"one","core","resolved",None,"core_index","now"),
            ("ext",2,"ext","external","resolved",None,"profile","now")])
        db.commit(); db.close()

    def test_initial_queue_deduplicates_aliases_by_stable_player_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dbpath=root/"queue.sqlite"; main=root/"main.sqlite"
            self.make_catalog_db(dbpath)
            c=sqlite3.connect(main); c.executescript("""
                CREATE TABLE players(pid INT,username TEXT,alias TEXT,
                  original_username TEXT,canonical_username TEXT,is_core_player INT);
                INSERT INTO players VALUES (1,'one','one-old','one','one',1);
            """)
            c.commit(); c.close()
            result=plan_initial_queue(dbpath,main,dbpath)
            self.assertEqual(result["players"],2)
            db=sqlite3.connect(dbpath)
            core=db.execute("SELECT player_key,username,year,month FROM tt_archive_queue WHERE player_id=1 ORDER BY year,month").fetchall()
            external=db.execute("SELECT player_key,username,year,month FROM tt_archive_queue WHERE player_id=2 ORDER BY year,month").fetchall()
            db.close()
            self.assertEqual([row[0] for row in core],["pid:1"]*3)
            self.assertEqual([row[2:] for row in core],[(2026,1),(2026,2),(2026,3)])
            self.assertEqual([row[0] for row in external],["pid:2"]*3)
            self.assertEqual([row[2:] for row in external],[(2026,1),(2026,2),(2026,3)])
            rosters=_queue_rosters(dbpath,root/"raw")
            with rosters["core"]["roster"].open(encoding="utf-8") as f:
                core_rows=list(csv.DictReader(f))
            self.assertEqual(len(core_rows),1)
            self.assertEqual(json.loads(core_rows[0]["requested_months"]),
                ["2026-01","2026-02","2026-03"])

    def test_backfill_adds_only_the_nearest_earlier_available_month(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dbpath=root/"queue.sqlite"; main=root/"main.sqlite"
            self.make_catalog_db(dbpath)
            c=sqlite3.connect(main); c.executescript("""
              CREATE TABLE players(pid INT,username TEXT,alias TEXT,original_username TEXT,
                canonical_username TEXT,is_core_player INT);
              INSERT INTO players VALUES (1,'one','one-old','one','one',1);
            """); c.commit(); c.close()
            # Queue only a January target month for player 1 and provide a
            # verified December archive in the cached archive list.
            from data_processing.titled_tuesday.tt2026_history import ensure_queue
            db=sqlite3.connect(dbpath); ensure_queue(db)
            db.executescript("""
              CREATE TABLE games(g INT PRIMARY KEY,wn TEXT,bn TEXT,start INT,finish INT,
                base INT,inc INT,yw INT,jw INT,jb INT,bad TEXT,conflict INT);
              CREATE TABLE owners(pid INT,g INT,side INT);
              CREATE TABLE gaps(pid INT,ym TEXT,reason TEXT);
              CREATE TABLE rating_history(player_id INT,game_id INT,finish INT,rating_post INT);
              INSERT INTO games VALUES (101,'one','ext',1767715200,1767715500,300,0,0,2000,1900,'',0);
              INSERT INTO owners VALUES (1,101,0);
              INSERT INTO tt_archive_queue VALUES ('pid:1','one',1,'one','core',2026,1,'[1]',1,'downloaded',NULL,'now');
            """); db.commit(); db.close()
            raw=root/"raw"; (raw/"core"/"1").mkdir(parents=True)
            marker={"pid":1,"username":"one","alias":"one","canonical_username":"one",
                "available_months":["2025-11","2025-12","2026-01"],
                "months":{"2026-01":{"sha256":"verified","games":1}}}
            (raw/"core"/"1"/"index.json").write_text(json.dumps(marker))
            result=plan_backfill_queue(dbpath,dbpath,raw)
            self.assertEqual(result["backfill_months_added"],1)
            db=sqlite3.connect(dbpath)
            months=db.execute("SELECT year,month FROM tt_archive_queue WHERE player_id=1 ORDER BY year,month").fetchall()
            db.close()
            self.assertEqual(months,[(2025,12),(2026,1)])

if __name__=="__main__": unittest.main()
