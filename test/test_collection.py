"""Offline tests for month-level recovery and permanent 410 handling."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from data_processing import collect


class CollectionResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)/"raw"
        self.row = {"username":"sample","player_id":"1"}
        self.profile = {"player_id":1,"username":"sample"}
        self.archives = {"archives":[
            "https://api.chess.com/pub/player/sample/games/2024/01",
            "https://api.chess.com/pub/player/sample/games/2024/02",
        ]}
        collect.API_PROGRESS_CALLBACK = None

    def tearDown(self):
        self.tmp.cleanup()

    def test_successful_month_is_reused_after_interruption(self):
        calls=[]
        paused={"done":False}
        def fake_get(path):
            calls.append(path)
            if path=="player/sample": return self.profile
            if path=="player/sample/games/archives": return self.archives
            if path=="player/sample/games/2024/01": return {"games":[{"id":1}]}
            if path=="player/sample/games/2024/02" and not paused["done"]:
                paused["done"]=True
                raise collect.RateLimitPause("synthetic pause")
            if path=="player/sample/games/2024/02": return {"games":[{"id":2}]}
            raise AssertionError(path)
        with patch.object(collect,"get",fake_get):
            with self.assertRaises(collect.RateLimitPause):
                collect.fetch_months(self.row,self.root,"2024-01","2024-03")
            marker=self.root/"1"/"index.json"
            saved=json.loads(marker.read_text())
            self.assertEqual(saved["months"]["2024-01"]["games"],1)
            result=collect.fetch_months(self.row,self.root,"2024-01","2024-03")
        self.assertEqual(result[1],0)
        self.assertEqual(result[4],1)
        self.assertEqual(result[5],1)
        self.assertEqual(calls.count("player/sample/games/2024/01"),1)
        self.assertEqual(calls.count("player/sample/games/2024/02"),2)
        final=json.loads(marker.read_text())
        self.assertEqual(final["status"],"complete")

    def test_http_410_is_persisted_and_not_retried(self):
        calls=[]
        def fake_get(path):
            calls.append(path)
            if path=="player/sample": return self.profile
            if path=="player/sample/games/archives": return {"archives":self.archives["archives"][:1]}
            if path=="player/sample/games/2024/01": raise collect.GoneError(path+" HTTP 410")
            raise AssertionError(path)
        with patch.object(collect,"get",fake_get):
            first=collect.fetch_months(self.row,self.root,"2024-01","2024-02")
            second=collect.fetch_months(self.row,self.root,"2024-01","2024-02")
        self.assertEqual(first[1],1)
        self.assertEqual(second[1],1)
        self.assertEqual(calls.count("player/sample/games/2024/01"),1)
        marker=json.loads((self.root/"1"/"index.json").read_text())
        self.assertTrue(marker["months"]["2024-01"]["permanent"])
        self.assertEqual(marker["status"],"complete_with_410")

    def test_stable_ids_in_pilot_skip_duplicate_month_downloads(self):
        calls=[]
        def fake_get(path):
            calls.append(path)
            if path=="player/sample": return self.profile
            raise AssertionError("pilot duplicate must not request archives")
        with patch.object(collect,"get",fake_get):
            result=collect.fetch_months(self.row,self.root,"2024-01","2026-01",
                                        known_player_ids={1})
        self.assertTrue(result[-1])
        self.assertEqual(calls,["player/sample"])

    def test_main_writes_machine_readable_progress(self):
        roster=Path(self.tmp.name)/"cohort.csv"
        roster.write_text("username,sources\nsample,TT\n",encoding="utf-8")
        def fake_get(path):
            if path=="player/sample": return self.profile
            if path=="player/sample/games/archives": return {"archives":[
                "https://api.chess.com/pub/player/sample/games/2024/01"]}
            if path=="player/sample/games/2024/01": return {"games":[{"id":1}]}
            raise AssertionError(path)
        collect.API_REQUESTS=0
        collect.API_BYTES=0
        collect.API_SECONDS=0.0
        collect.API_TIMES.clear()
        with patch.object(collect,"get",fake_get), patch.object(
                sys,"argv",["collect",str(roster),str(self.root),"--limit","1"]):
            collect.main()
        progress=json.loads((self.root/"progress.json").read_text())
        self.assertEqual(progress["pipeline_version"],"blitz_wdl_v2")
        self.assertEqual(progress["total_candidate_accounts"],1)
        self.assertEqual(progress["completed_accounts"],1)
        self.assertEqual(progress["pending_accounts"],0)
        self.assertEqual(progress["raw_games"],1)
        self.assertEqual(progress["downloaded_archive_months"],1)


if __name__=="__main__":
    unittest.main()
