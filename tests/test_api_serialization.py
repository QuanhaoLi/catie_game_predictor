import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from data_processing.collect import SerialAPIRequest


class PubAPIInterprocessTests(unittest.TestCase):
    def test_429_cooldown_is_shared_with_other_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock_path = Path(tmp) / "api.lock"
            with patch("data_processing.collect.API_LOCK_PATH", lock_path):
                with SerialAPIRequest() as request_lock:
                    request_lock.defer(0.6)

            child = r"""
import sys, time
from pathlib import Path
import data_processing.collect as collect
collect.API_LOCK_PATH = Path(sys.argv[1])
started = time.monotonic()
with collect.SerialAPIRequest():
    print(time.monotonic() - started)
"""
            result = subprocess.run(
                [sys.executable, "-c", child, str(lock_path)],
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertGreaterEqual(float(result.stdout.strip()), 0.3)


if __name__ == "__main__":
    unittest.main()
