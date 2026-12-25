import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from data_processing.pack import ROW, readbin
from data_processing.rating_band import prepare_rating_band


def _stamp(year, month, day):
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp())


class RatingBandPackTests(unittest.TestCase):
    def test_half_open_band_and_temporal_validation_split(self):
        records = np.zeros(4, dtype=ROW)
        records["g"] = [11, 12, 13, 14]
        records["pid"] = [1, 2, 3, 4]
        records["side"] = 0
        records["y"] = [0, 1, 2, 0]
        records["r"] = [499, 500, 999, 1000]
        records["t"] = [_stamp(2025, 9, 1), _stamp(2025, 9, 1),
                         _stamp(2025, 10, 3), _stamp(2025, 10, 3)]
        records["x"][:, :15, 2] = 1
        records["x"][:, 15, 0] = records["r"]
        records["x"][:, 15, 1] = records["r"]

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            source = tmp / "source.bin"
            records.tofile(source)
            manifest = prepare_rating_band(source, tmp / "band")
            train = readbin(tmp / "band" / "train.bin")
            valid = readbin(tmp / "band" / "valid.bin")
            self.assertEqual(len(train), 1)
            self.assertEqual(len(valid), 1)
            self.assertEqual(int(train[0]["r"]), 500)
            self.assertEqual(int(valid[0]["r"]), 999)
            self.assertEqual(manifest["target_game_overlap"], 0)


if __name__ == "__main__":
    unittest.main()
