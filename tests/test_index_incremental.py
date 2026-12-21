"""A second archive stage must append months for an already indexed player."""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from data_processing.collect import digest
from data_processing.index_games import index

class IncrementalIndexTests(unittest.TestCase):
    def test_second_stage_month_is_indexed_without_duplicating_first_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"raw"; home=root/"1"; home.mkdir(parents=True)
            marker=home/"index.json"; db=Path(tmp)/"games.sqlite"
            info={"pid":1,"username":"one","alias":"one","lo":"2024-01","hi":"2026-01",
                  "available_months":["2024-12","2025-01"],"months":{}}
            def archive(gid,month):
                year,mm=month.split("-"); second=str(gid%59+1).zfill(2)
                day="31" if year=="2024" else "01"
                start=f"{year}.{mm}.{day}"
                pgn=(f'[UTCDate "{start}"]\n[UTCTime "00:00:{second}"]\n[Result "1-0"]\n'
                     '[White "one"]\n[Black "two"]\n[WhiteElo "1200"]\n[BlackElo "1250"]\n')
                return {"schema":"compact_game_v2","games":[{"rules":"chess","time_class":"blitz",
                    "time_control":"300","end_time":int(1735689600 if year=="2024" else 1735776000),
                    "url":f"https://www.chess.com/game/live/{gid}","rated":True,
                    "white":{"username":"one","rating":1200,"result":"win"},
                    "black":{"username":"two","rating":1250,"result":"resigned"},
                    "pgn_start":int(1735603201 if year=="2024" else 1735689601),
                    "pgn_result":"1-0","pgn_white":"one","pgn_black":"two",
                    "pgn_white_elo":1200,"pgn_black_elo":1250}]}
            def save(month,gid):
                blob=gzip.compress(json.dumps(archive(gid,month),separators=(",",":")).encode(),mtime=0)
                (home/(month+".json.gz")).write_bytes(blob)
                info["months"][month]={"sha256":digest(blob),"games":1,"schema":"compact_game_v2"}
            save("2025-01",101)
            marker.write_text(json.dumps(info))
            index(root,db,complete_only=False)
            save("2024-12",100)
            marker.write_text(json.dumps(info))
            index(root,db,append=True,complete_only=False)
            import sqlite3
            c=sqlite3.connect(db)
            self.assertEqual(c.execute("SELECT count(*) FROM spans").fetchone()[0],1)
            self.assertEqual(c.execute("SELECT count(*) FROM games").fetchone()[0],2)
            self.assertEqual(c.execute("SELECT count(*) FROM owners").fetchone()[0],2)
            self.assertEqual(c.execute("SELECT count(*) FROM archive_manifest WHERE status='downloaded'").fetchone()[0],2)
            c.close()

if __name__=="__main__": unittest.main()
