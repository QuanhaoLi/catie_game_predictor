"""Canonical little-endian row and feature layout for packed WDL data."""
import numpy as np

ROW=np.dtype([("g","<i8"),("pid","<i8"),("side","<i4"),("y","<i4"),
    ("r","<i4"),("t","<i8"),("eid","<i8"),("hist","<i8",(15,)),
    ("x","<f4",(16,7))])
RECORD_SIZE=ROW.itemsize
SEQUENCE_LENGTH=16
HISTORY_LENGTH=15
FEATURE_COUNT=7
CONTINUOUS_COLUMNS=(0,1,5,6)

if RECORD_SIZE!=612:
    raise RuntimeError(f"unexpected packed record size: {RECORD_SIZE}")
