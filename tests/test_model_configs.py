import json
import unittest
from pathlib import Path

from train_baseline.models import B7MLP
from train_transformer.M_N_model.ar3 import load_model_config
from train_transformer.T_P_model.run_model import build_args


class ModelConfigTests(unittest.TestCase):
    def test_seed42_baseline_config_matches_fixed_model_shapes(self):
        root=Path("train_baseline/configs")
        configs={p.stem:json.loads(p.read_text()) for p in root.glob("B*.json")}
        self.assertEqual(set(configs),{"B4","B5","B6","B7"})
        self.assertTrue(all(c["seed"]==42 and c["model_id"]==k for k,c in configs.items()))
        self.assertEqual(configs["B4"]["model"]["n_estimators"],300)
        self.assertEqual(configs["B5"]["model"]["iterations"],1000)
        self.assertEqual(configs["B6"]["model"]["objective"],"multi:softprob")
        mlp=B7MLP(tuple(configs["B7"]["model"]["hidden"]),configs["B7"]["model"]["dropout"])
        self.assertEqual(sum(p.numel() for p in mlp.parameters()),150915)

    def test_transformer_configs_are_per_model_and_family_local(self):
        tp=Path("train_transformer/T_P_model/configs")
        mn=Path("train_transformer/M_N_model/configs")
        tp_ids={json.loads(p.read_text())["model_id"] for p in tp.glob("[TP]_*.json")}
        mn_ids={json.loads(p.read_text())["model_id"] for p in mn.glob("[MN]_*.json")}
        expected={f"{series}{h}{mode}" for series in "TPMN"
            for h in (15,10,5,0) for mode in "ULEC"}
        self.assertEqual(tp_ids|mn_ids,expected)
        self.assertFalse(tp_ids&mn_ids)
        self.assertEqual(len(tp_ids),32)
        self.assertEqual(len(mn_ids),32)
        self.assertTrue(all(json.loads(p.read_text())["training"]["batch_policy"]["name"]=="oom_backoff"
            for p in list(tp.glob("[TP]_*.json"))+list(mn.glob("[MN]_*.json"))))

    def test_family_entrypoints_resolve_per_model_config(self):
        _,t_cfg,args=build_args(Path("train_transformer/T_P_model/configs/T_15_L.json"),"cpu",True)
        self.assertEqual(t_cfg["model_id"],"T15L")
        self.assertEqual(args.batch,1024)
        _,m_cfg=load_model_config("M15L")
        self.assertEqual(m_cfg["series"],"M")
        self.assertEqual(m_cfg["weight_mode"],"linear")


if __name__=="__main__": unittest.main()
