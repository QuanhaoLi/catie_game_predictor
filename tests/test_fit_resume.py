"""Tiny CPU integration check for fit checkpoint resume and completion skip."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from data_processing.pack import ROW


def write_tiny_pack(path):
    data=np.zeros(12,dtype=ROW)
    data["g"]=np.arange(1,len(data)+1)
    data["pid"]=np.arange(101,101+len(data))
    data["side"]=np.arange(len(data))%2
    data["y"]=np.arange(len(data))%3
    data["r"]=2500
    data["t"]=1762000000+np.arange(len(data))*100
    data["x"][:,:15,2]=1
    data["x"][:,15,1]=2500
    data["x"][:,15,5]=300
    data.tofile(path)


class FitResumeTests(unittest.TestCase):
    def test_completed_latest_checkpoint_resumes_and_skips(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            train=root/"train.bin"
            valid=root/"valid.bin"
            out=root/"T0U"
            write_tiny_pack(train)
            write_tiny_pack(valid)
            command=[sys.executable,"-m","train_transformer.T_P_model.fit","uniform",str(train),str(out),
                     "--valid",str(valid),"--device","cpu","--seed","42","--batch","4",
                     "--epochs","1","--model-size","pilot_40k",
                     "--history-length","0","--model-id","T0U","--resume"]
            subprocess.run(command,check=True,capture_output=True,text=True)
            self.assertTrue((out/"latest.pt").is_file())
            self.assertTrue((out/"model.pt").is_file())
            self.assertTrue((out/"completion.json").is_file())
            completion=json.loads((out/"completion.json").read_text())
            self.assertEqual(completion["status"],"complete")
            (out/"completion.json").unlink()
            resumed=subprocess.run(command,check=True,capture_output=True,text=True)
            self.assertIn("resuming T0U from step",resumed.stdout)
            self.assertTrue((out/"completion.json").is_file())
            skipped=subprocess.run(command,check=True,capture_output=True,text=True)
            self.assertIn("already complete",skipped.stdout)


if __name__=="__main__":
    unittest.main()
