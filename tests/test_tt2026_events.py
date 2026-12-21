"""Offline coverage for official TT round/group collection and compact caches."""
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch

from data_processing.titled_tuesday import tt2026_events

class TitledTuesdayEventsTests(unittest.TestCase):
    def test_group_game_player_objects_and_cached_stringified_objects_normalize(self):
        raw={"url":"https://www.chess.com/live/game/7001",
            "white":{"username":"WhiteName","@id":"https://api.chess.com/pub/player/WhiteName"},
            "black":{"username":"BlackName","@id":"https://api.chess.com/pub/player/BlackName"},
            "time_control":"300+0","time_class":"blitz","rules":"chess",
            "pgn":"discard","fen":"discard"}
        clean=tt2026_events._sanitize_game(raw)
        self.assertEqual(clean["white_username"],"whitename")
        self.assertEqual(clean["black_username"],"blackname")
        legacy=dict(clean)
        legacy["white_username"]="{'rating': 2500, 'username': 'WhiteName'}"
        legacy["black_username"]="{'rating': 2400, 'username': 'BlackName'}"
        normalized=tt2026_events._sanitize_game(legacy)
        self.assertEqual(normalized["white_username"],"whitename")
        self.assertEqual(normalized["black_username"],"blackname")

    def test_cached_legacy_group_is_repaired_without_an_api_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache=Path(tmp)/"group.json"
            cache.write_text(json.dumps({"players":[{"username":"whitename"}],"games":[{
                "game_id":7001,"game_url":"https://www.chess.com/live/game/7001",
                "white_username":"{'rating': 2500, 'username': 'WhiteName'}",
                "black_username":"{'rating': 2400, 'username': 'BlackName'}",
                "time_control":"300+0","time_class":"blitz","rules":"chess",
                "pgn":"must be removed","fen":"must be removed"}]}),encoding="utf-8")
            progress={"cached_responses":0,"total_requests":0,"successful_requests":0,"failed_requests":0}
            value=tt2026_events._cache_json(cache,
                lambda: (_ for _ in ()).throw(AssertionError("cache should avoid API")),
                progress,tt2026_events._sanitize_group)
            self.assertEqual(value["games"][0]["white_username"],"whitename")
            stored=cache.read_text()
            self.assertNotIn("must be removed",stored)
            self.assertNotIn("'rating': 2500",stored)
            self.assertEqual(progress["total_requests"],0)

    def test_round_groups_are_walked_deduplicated_and_cached_without_pgn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); catalog=root/"events.csv"; dbpath=root/"tt.sqlite"
            slug="titled-tuesday-blitz-december-08-2026-1234567"
            catalog.write_text("event_id,event_date,split,source_url\n"
                f"1234567,2026-12-08,test,https://www.chess.com/tournament/live/{slug}\n",
                encoding="utf-8")
            calls=[]
            def game(gid,white,black):
                return {"url":f"https://www.chess.com/game/live/{gid}",
                    "white":f"https://api.chess.com/pub/player/{white}",
                    "black":f"https://api.chess.com/pub/player/{black}",
                    "time_control":"300+0","time_class":"blitz","rules":"chess",
                    "pgn":"moves must not persist","fen":"omit"}
            payloads={
                "tournament/"+slug:{"name":"TT","status":"finished",
                    "finish_time":int(datetime(2026,12,8,20,tzinfo=timezone.utc).timestamp()),
                    "settings":{"rules":"chess","time_class":"blitz","time_control":"300+0",
                        "registered_user_count":3,"total_rounds":1},
                    "rounds":["https://api.chess.com/pub/tournament/"+slug+"/1"],
                    "players":[{"username":"one"}]},
                "tournament/"+slug+"/1":{"players":[{"username":"one"},{"username":"two"}],
                    "groups":["https://api.chess.com/pub/tournament/"+slug+"/1/1",
                               "https://api.chess.com/pub/tournament/"+slug+"/1/2"]},
                "tournament/"+slug+"/1/1":{"players":[{"username":"one"},{"username":"two"}],
                    "games":[game(101,"one","two"),game(102,"one","three")]},
                "tournament/"+slug+"/1/2":{"players":[{"username":"three"}],
                    "games":[game(101,"one","two")]}}
            def fake_get(endpoint):
                calls.append(endpoint)
                return payloads[endpoint]
            with patch.object(tt2026_events.collect,"get",side_effect=fake_get):
                progress=tt2026_events.collect_catalog(catalog,root/"raw",dbpath,expected_rounds=1)
            self.assertEqual(progress["successful_requests"],4)
            self.assertEqual(len(calls),4)
            db=sqlite3.connect(dbpath)
            event=db.execute("SELECT split,validation_status,rounds_seen,groups_seen,raw_game_count,unique_game_count,duplicate_game_count FROM tt_events").fetchone()
            self.assertEqual(event,("test","verified",1,2,3,2,1))
            self.assertEqual(db.execute("SELECT count(*) FROM tt_games").fetchone()[0],2)
            self.assertEqual(db.execute("SELECT count(DISTINCT username) FROM tt_players").fetchone()[0],3)
            db.close()
            for path in (root/"raw").rglob("*.json"):
                body=path.read_text()
                self.assertNotIn('"pgn"',body)
                self.assertNotIn('"fen"',body)

    def test_missing_group_marks_event_for_review_without_stopping_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); catalog=root/"events.csv"; dbpath=root/"tt.sqlite"
            slug="titled-tuesday-blitz-january-06-2026-6140433"
            catalog.write_text("event_id,event_date,split,source_url\n"
                f"6140433,2026-01-06,test,https://www.chess.com/tournament/live/{slug}\n",encoding="utf-8")
            profile={"status":"finished","finish_time":int(datetime(2026,1,6,20,tzinfo=timezone.utc).timestamp()),
                "settings":{"rules":"chess","time_class":"blitz","time_control":"300+0","total_rounds":1},
                "rounds":["https://api.chess.com/pub/tournament/"+slug+"/1"],"players":[]}
            def fake_get(endpoint):
                if endpoint=="tournament/"+slug: return profile
                if endpoint=="tournament/"+slug+"/1":
                    return {"players":[],"groups":["https://api.chess.com/pub/tournament/"+slug+"/1/1"]}
                if endpoint=="tournament/"+slug+"/1/1": raise ValueError("HTTP 404")
                raise AssertionError(endpoint)
            with patch.object(tt2026_events.collect,"get",side_effect=fake_get):
                tt2026_events.collect_catalog(catalog,root/"raw",dbpath,expected_rounds=1)
            db=sqlite3.connect(dbpath)
            self.assertEqual(db.execute("SELECT split,validation_status FROM tt_events").fetchone(),("review","review"))
            self.assertEqual(db.execute("SELECT status FROM tt_groups").fetchone()[0],"error")
            db.close()

    def test_event_with_wrong_control_moves_to_review(self):
        self.assertEqual(tt2026_events._normalized_control("300+0"),"300+0")
        self.assertEqual(tt2026_events._normalized_control(300,0),"300+0")

if __name__=="__main__": unittest.main()
