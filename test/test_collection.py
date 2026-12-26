"""Offline checks for compact monthly archives, resume, and pilot ID skips."""
import json
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
import unittest
from datetime import datetime,timezone
from unittest.mock import patch

from data_processing import collect
from data_processing.index_games import parse

class CollectionResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.root=Path(self.tmp.name)/"raw"
        self.row={"username":"sample","player_id":"1"}
        self.profile={"player_id":1,"username":"sample"}
        self.archives={"archives":[
            "https://api.chess.com/pub/player/sample/games/2024/01",
            "https://api.chess.com/pub/player/sample/games/2024/02",
            "https://api.chess.com/pub/player/sample/games/2025/01",
            "https://api.chess.com/pub/player/sample/games/2025/02"]}
        collect.API_PROGRESS_CALLBACK=None

    def tearDown(self): self.tmp.cleanup()

    def game(self,gid,month="2024-01"):
        year,month_num=month.split("-")
        second=int(gid)%59+1
        pgn=(f'[UTCDate "{year}.{month_num}.01"]\n[UTCTime "00:00:{second:02d}"]\n'
             '[Result "1-0"]\n[White "sample"]\n[Black "opponent"]\n'
             '[WhiteElo "1200"]\n[BlackElo "1300"]\n')
        end=int(datetime.fromisoformat(f"{year}-{month_num}-01T00:00:{second+99:02d}+00:00").timestamp()) if second+99<60 else int(datetime.fromisoformat(f"{year}-{month_num}-01T00:02:00+00:00").timestamp())
        return {"rules":"chess","time_class":"blitz","time_control":"300",
            "end_time":end,"url":f"https://www.chess.com/game/live/{gid}","rated":True,
            "white":{"username":"sample","rating":1200,"result":"win"},
            "black":{"username":"opponent","rating":1300,"result":"resigned"},
            "pgn":pgn,"fen":"discard me","tcn":"discard me too"}

    def test_successful_month_is_reused_and_429_preserves_queued_writes(self):
        calls=[]; paused={"done":False}
        def fake_get(path):
            calls.append(path)
            if path=="player/sample": return self.profile
            if path=="player/sample/games/archives": return self.archives
            raise AssertionError(path)
        def fake_bytes(path):
            calls.append(path)
            if path.endswith("/2025/01"): return json.dumps({"games":[self.game(1,"2025-01")]}).encode()
            if path.endswith("/2025/02") and not paused["done"]:
                paused["done"]=True
                raise collect.RateLimitPause("synthetic pause")
            if path.endswith("/2025/02"): return json.dumps({"games":[self.game(2,"2025-02")]}).encode()
            raise AssertionError(path)
        with patch.object(collect,"get",fake_get),patch.object(collect,"get_bytes",fake_bytes):
            with collect.ArchiveWriter() as writer:
                with self.assertRaises(collect.RateLimitPause):
                    collect.fetch_months(self.row,self.root,"2025-01","2025-03",
                        writer=writer,years=("2025",))
            marker=self.root/"1"/"index.json"
            saved=json.loads(marker.read_text())
            self.assertEqual(saved["months"]["2025-01"]["games"],1)
            compact=json.loads(__import__("gzip").decompress((self.root/"1"/"2025-01.json.gz").read_bytes()))
            self.assertEqual(compact["schema"],"compact_game_v2")
            self.assertNotIn("pgn",compact["games"][0])
            side,indexed=parse(compact["games"][0],{"sample"})
            self.assertEqual(side,0)
            self.assertGreater(indexed[3],0)
            self.assertEqual(indexed[10:12],(1200,1300))
            with collect.ArchiveWriter() as writer:
                result=collect.fetch_months(self.row,self.root,"2025-01","2025-03",
                    writer=writer,years=("2025",))
        self.assertEqual(result[1],0)
        self.assertEqual(result[4],1)
        self.assertEqual(result[5],1)
        self.assertEqual(calls.count("player/sample/games/2025/01"),1)
        self.assertEqual(calls.count("player/sample/games/2025/02"),2)
        self.assertEqual(json.loads(marker.read_text())["status"],"complete")

    def test_http_410_is_persisted_and_not_retried(self):
        calls=[]
        def fake_get(path):
            calls.append(path)
            if path=="player/sample": return self.profile
            if path=="player/sample/games/archives": return {"archives":[
                "https://api.chess.com/pub/player/sample/games/2025/01"]}
            raise AssertionError(path)
        def fake_bytes(path):
            calls.append(path); raise collect.GoneError(path+" HTTP 410")
        with patch.object(collect,"get",fake_get),patch.object(collect,"get_bytes",fake_bytes):
            with collect.ArchiveWriter() as writer:
                first=collect.fetch_months(self.row,self.root,"2025-01","2025-02",
                    writer=writer,years=("2025",))
            with collect.ArchiveWriter() as writer:
                second=collect.fetch_months(self.row,self.root,"2025-01","2025-02",
                    writer=writer,years=("2025",))
        self.assertEqual(first[1],1); self.assertEqual(second[1],1)
        self.assertEqual(calls.count("player/sample/games/2025/01"),1)
        marker=json.loads((self.root/"1"/"index.json").read_text())
        self.assertTrue(marker["months"]["2025-01"]["permanent"])
        self.assertEqual(marker["status"],"complete_with_410")

    def test_stable_ids_in_pilot_skip_duplicate_month_downloads(self):
        calls=[]
        def fake_get(path):
            calls.append(path)
            if path=="player/sample": return self.profile
            raise AssertionError("pilot duplicate must not request archives")
        with patch.object(collect,"get",fake_get):
            result=collect.fetch_months(self.row,self.root,"2024-01","2026-01",known_player_ids={1})
        self.assertTrue(result[-1]); self.assertEqual(calls,["player/sample"])

    def test_existing_2024_cache_is_preserved_while_only_2025_is_selected(self):
        import gzip
        home=self.root/"1"; home.mkdir(parents=True)
        cached_2024=gzip.compress(json.dumps({"schema":"compact_game_v2",
            "games":[{"url":"existing-2024-game"}]}).encode())
        (home/"2024-02.json.gz").write_bytes(cached_2024)
        marker={"pid":1,"username":"sample","canonical_username":"sample",
            "alias":"sample","lo":"2024-01","hi":"2026-01","status":"complete",
            "available_months":["2024-02","2025-01","2025-02"],
            "months":{"2024-02":{"sha256":collect.digest(cached_2024),"games":1,
                "schema":"compact_game_v2"}}}
        (home/"index.json").write_text(json.dumps(marker),encoding="utf-8")
        requested=[]
        def only_2025(path):
            requested.append(path)
            if path.endswith("/2025/01"): return json.dumps({"games":[self.game(200,"2025-01")]}).encode()
            if path.endswith("/2025/02"): return json.dumps({"games":[self.game(201,"2025-02")]}).encode()
            raise AssertionError(path)
        with patch.object(collect,"get",side_effect=AssertionError("cached profile/archive index expected")),\
             patch.object(collect,"get_bytes",only_2025):
            with collect.ArchiveWriter() as writer:
                result=collect.fetch_months(self.row,self.root,"2024-01","2026-01",
                    writer=writer,years=("2025",),cached_info=marker)
        self.assertEqual(result[1],0)
        self.assertEqual(requested,["player/sample/games/2025/01","player/sample/games/2025/02"])
        final=json.loads((home/"index.json").read_text())
        self.assertIn("2024-02",final["months"])
        self.assertEqual((home/"2024-02.json.gz").read_bytes(),cached_2024)

    def test_exact_requested_months_can_be_collected_without_year_wide_fetch(self):
        calls=[]
        archived={"pid":1,"username":"sample","canonical_username":"sample",
            "alias":"sample","lo":"2025-01","hi":"2027-01","status":"complete",
            "available_months":["2025-12","2026-01","2026-03"],"months":{}}
        def fake_bytes(path):
            calls.append(path)
            if path.endswith("/2026/01"):
                return json.dumps({"games":[self.game(901,"2026-01")]}).encode()
            raise AssertionError(path)
        with patch.object(collect,"get",side_effect=AssertionError("cached profile/archive index expected")),\
             patch.object(collect,"get_bytes",fake_bytes):
            with collect.ArchiveWriter() as writer:
                result=collect.fetch_months(self.row,self.root,"2025-01","2027-01",
                    writer=writer,years=("2025",),cached_info=archived,
                    requested_months=("2026-01","2026-02"))
        self.assertEqual(result[1],0)
        self.assertEqual(calls,["player/sample/games/2026/01"])
        final=json.loads((self.root/"1"/"index.json").read_text())
        self.assertIn("2026-01",final["months"])
        self.assertNotIn("2026-02",final["months"])

    def test_direct_month_mode_skips_archive_index_and_marks_404_terminal(self):
        calls=[]
        archived={"pid":1,"username":"sample","canonical_username":"sample",
            "alias":"sample","lo":"2025-01","hi":"2027-01","status":"complete",
            "available_months":[],"months":{}}
        def fake_bytes(path):
            calls.append(path)
            if path.endswith("/2026/02"):
                raise collect.MissingArchiveError(path+" HTTP 404")
            if path.endswith("/2026/01"):
                return json.dumps({"games":[self.game(902,"2026-01")]}).encode()
            raise AssertionError(path)
        with patch.object(collect,"get",side_effect=AssertionError("must not request /archives")),\
             patch.object(collect,"get_bytes",fake_bytes):
            with collect.ArchiveWriter() as writer:
                result=collect.fetch_months(self.row,self.root,"2025-01","2027-01",
                    writer=writer,years=("2025",),cached_info=archived,
                    requested_months=("2026-01","2026-02"),direct_months=True)
        self.assertEqual(result[1],0)
        self.assertEqual(calls,["player/sample/games/2026/01","player/sample/games/2026/02"])
        final=json.loads((self.root/"1"/"index.json").read_text())
        self.assertTrue(final["months"]["2026-02"]["missing"])
        self.assertTrue(final["months"]["2026-02"]["terminal"])

    def test_exact_pilot_username_skips_profile_request(self):
        roster=Path(self.tmp.name)/"cohort.csv"
        roster.write_text("username,sources\nsample,TT\n",encoding="utf-8")
        known=Path(self.tmp.name)/"pilot.csv"
        known.write_text("username,player_id\nsample,1\n",encoding="utf-8")
        with patch.object(sys,"argv",["collect",str(roster),str(self.root),"--limit","1",
                "--known-player-ids",str(known)]),patch.object(collect,"get",side_effect=AssertionError("must skip")):
            collect.main()
        self.assertEqual(json.loads((self.root/"already_in_pilot.json").read_text())["sample"],1)

    def test_cli_rejects_new_2024_download_requests(self):
        roster=Path(self.tmp.name)/"cohort.csv"
        roster.write_text("username,sources\nsample,TT\n",encoding="utf-8")
        with patch.object(sys,"argv",["collect",str(roster),str(self.root),"--years","2024"]),\
             patch.object(collect,"get",side_effect=AssertionError("must not call API")):
            with self.assertRaises(SystemExit) as exc: collect.main()
        self.assertEqual(exc.exception.code,2)

    def test_successful_http_request_has_no_fixed_sleep_and_requests_gzip(self):
        class Response:
            status_code=200
            headers={"Content-Length":"2"}
            content=b"{}"
            elapsed=timedelta(milliseconds=20)
            def json(self): return {"ok":True}
        with patch.object(collect.API_SESSION,"get",return_value=Response()) as get,\
             patch.object(collect.time,"sleep",side_effect=AssertionError("success request slept")):
            self.assertEqual(collect.request("test",parse_json=True),{"ok":True})
        self.assertEqual(get.call_count,1)
        self.assertEqual(get.call_args.kwargs["headers"]["Accept-Encoding"],"gzip")

    def test_main_reports_download_and_processing_metrics(self):
        roster=Path(self.tmp.name)/"cohort.csv"
        roster.write_text("username,sources\nsample,TT\n",encoding="utf-8")
        def fake_get(path):
            if path=="player/sample": return self.profile
            if path=="player/sample/games/archives": return {"archives":[
                "https://api.chess.com/pub/player/sample/games/2025/01"]}
            raise AssertionError(path)
        def fake_bytes(path): return json.dumps({"games":[self.game(3,"2025-01")]}).encode()
        with patch.object(collect,"get",fake_get),patch.object(collect,"get_bytes",fake_bytes),patch.object(
                sys,"argv",["collect",str(roster),str(self.root),"--limit","1","--years","2025"]):
            collect.main()
        progress=json.loads((self.root/"progress.json").read_text())
        self.assertEqual(progress["pipeline_version"],"blitz_wdl_v2")
        self.assertEqual(progress["total_candidate_accounts"],1)
        self.assertEqual(progress["completed_accounts"],1)
        self.assertEqual(progress["pending_accounts"],0)
        self.assertEqual(progress["raw_games"],1)
        self.assertEqual(progress["downloaded_archive_months"],1)
        self.assertIn("http_average_success_seconds",progress)
        self.assertIn("json_parse_seconds_total",progress)
        self.assertIn("disk_write_seconds_total",progress)

if __name__=="__main__": unittest.main()
