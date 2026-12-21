import json
import threading
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_processing.collect import ArchiveWriter


class ArchiveWriterThreadTests(unittest.TestCase):
    def test_local_compaction_workers_run_concurrently(self):
        barrier=threading.Barrier(3)
        lock=threading.Lock()
        active=0
        maximum=0

        def fake_compact(doc):
            nonlocal active,maximum
            with lock:
                active+=1
                maximum=max(maximum,active)
            barrier.wait(timeout=5)
            with lock:active-=1
            return {"schema":"compact_game_v2","games":[]},len(doc["games"])

        with tempfile.TemporaryDirectory() as tmp, patch("data_processing.collect._compact_document",fake_compact):
            with ArchiveWriter(max_pending=3,workers=3) as writer:
                futures=[writer.submit(Path(tmp)/f"{i}.json.gz",json.dumps({"games":[]}).encode())
                    for i in range(3)]
                results=[future.result(timeout=10) for future in futures]
            self.assertEqual(maximum,3)
            self.assertTrue(all(row["schema"]=="compact_game_v2" for row in results))


if __name__=="__main__":unittest.main()
