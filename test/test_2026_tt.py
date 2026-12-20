"""Offline checks for the frozen 2026 Titled Tuesday event catalog."""
import csv
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_processing import test_2026_tt

class FinalTestCatalogTests(unittest.TestCase):
    def test_legacy_runner_is_gated_without_any_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            config=Path(tmp)/"config.json"
            config.write_text(json.dumps({"build_enabled":False}),encoding="utf-8")
            with patch.object(test_2026_tt,"build_participant_rosters",
                              side_effect=AssertionError("disabled test must not call APIs")):
                result=test_2026_tt.build_test_dataset(config)
        self.assertEqual(result["status"],"disabled")

    def test_event_roster_cache_keeps_only_names_and_round_urls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            slug="titled-tuesday-blitz-january-06-2026-6140433"
            event={6140433:{"slug":slug,"date":"2026-01-06","split":"test",
                "source_url":"https://www.chess.com/tournament/live/"+slug}}
            calls=[]
            def fake_get(path):
                calls.append(path)
                if path=="tournament/"+slug:
                    return {"players":[{"username":"one"}],"rounds":[
                        "https://api.chess.com/pub/tournament/"+slug+"/1"]}
                if path=="tournament/"+slug+"/1":
                    return {"players":[{"username":"one"},{"username":"two"}],
                            "games":[{"pgn":"moves must not persist","fen":"omit"}]}
                raise AssertionError(path)
            with patch.object(test_2026_tt.collect,"get",fake_get):
                people_file,people,errors=test_2026_tt.build_participant_rosters(event,root)
                self.assertEqual(people,{"one":{"6140433"},"two":{"6140433"}})
                self.assertEqual(errors,[])
                cached=json.loads((root/"rosters"/(str(6140433)+"-01.json")).read_text())
                self.assertEqual(cached,{"players":["one","two"]})
                for path in root.rglob("*.json"):
                    text=path.read_text()
                    self.assertNotIn("moves must not persist",text)
                    self.assertNotIn('"pgn"',text)
                first_calls=list(calls); calls.clear()
                test_2026_tt.build_participant_rosters(event,root)
            self.assertEqual(calls,[])
            with people_file.open(encoding="utf-8") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual({row["username"] for row in rows},{"one","two"})

    def test_event_mapping_uses_tournament_ids_and_split_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/"test.sqlite"; events=Path(tmp)/"events.csv"
            c=sqlite3.connect(db)
            c.execute("CREATE TABLE games(g INTEGER PRIMARY KEY,tour TEXT,start INT,bad TEXT,conflict INT,yw INT)")
            c.executemany("INSERT INTO games VALUES (?,?,?,?,?,?)",[
                (101,"https://api.chess.com/pub/tournament/titled-tuesday-6140433",1767700000,"",0,0),
                (102,"https://api.chess.com/pub/tournament/titled-tuesday-31273148",1797300000,"",0,1),
                (103,"https://api.chess.com/pub/tournament/titled-tuesday-999",1765000000,"",0,1)])
            c.commit();c.close()
            mapping={6140433:{"date":"2026-01-06","split":"test"},
                     31273148:{"date":"2026-12-15","split":"seen"}}
            out=test_2026_tt.build_event_file(db,mapping,events)
            with events.open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
            self.assertEqual([(int(r["g"]),int(r["eid"]),r["split"]) for r in rows],
                             [(101,6140433,"test"),(102,31273148,"seen")])
            self.assertEqual(out["6140433"]["targets"],1)
            self.assertEqual(out["31273148"]["targets"],1)

if __name__=="__main__": unittest.main()
