"""History ablations preserve parameters and exclude truncated tokens."""
import unittest
import json
from pathlib import Path

import numpy as np
import torch

from train_transformer.T_P_model.fit import BatchSampler, MODEL_SPECS, WDL
from train_transformer.T_P_model.history_ablation import model_id


def old_forward(model,x):
    h=model.proj(x)+model.pos
    for layer in model.blocks:
        h=layer(h)
    return model.head(model.norm(h[:,-1]))


class HistoryLengthTests(unittest.TestCase):
    def test_ids_use_history_length_without_padding(self):
        self.assertEqual(model_id("P",10,"L"),"P10L")
        self.assertEqual(model_id("T",5,"E"),"T5E")
        self.assertEqual(model_id("T",0,"U"),"T0U")
        self.assertNotEqual(model_id("P",0,"U"),"P40U")

    def test_card_queues_match_requested_order(self):
        cfg=json.loads(Path("train_transformer/T_P_model/configs/history_ablation_seed42.json").read_text())
        expected={
            "A":["T10U","T5U","T0U","P10U","P5U","P0U"],
            "B":["T10L","T5L","T0L","P10L","P5L","P0L"],
            "C":["T10E","T5E","T0E","P10E","P5E","P0E"],
            "D":["T10C","T5C","T0C","P10C","P5C","P0C"]}
        self.assertEqual(cfg["card_queues"],expected)

    def test_15_token_path_is_the_original_forward(self):
        torch.manual_seed(42)
        for size,(_,_,_,_,expected) in MODEL_SPECS.items():
            model=WDL(size,15).eval()
            self.assertEqual(sum(p.numel() for p in model.parameters()),expected)
            x=torch.randn(4,16,7)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(x),old_forward(model,x)))

    def test_shorter_history_ignores_removed_positions(self):
        torch.manual_seed(42)
        for size,(_,_,_,_,expected) in MODEL_SPECS.items():
            for history_length in (10,5,0):
                model=WDL(size,history_length).eval()
                self.assertEqual(sum(p.numel() for p in model.parameters()),expected)
                x=torch.randn(3,16,7)
                changed=x.clone()
                removed=15-history_length
                if removed:
                    changed[:,:removed,:]=torch.randn_like(changed[:,:removed,:])*1000
                with torch.no_grad():
                    before=model(x)
                    after=model(changed)
                self.assertTrue(torch.equal(before,after),(size,history_length))
                self.assertEqual(tuple(before.shape),(3,3))
                self.assertTrue(torch.isfinite(before).all())

    def test_target_token_remains_live_at_zero_history(self):
        torch.manual_seed(7)
        model=WDL("pilot_40k",0).eval()
        x=torch.randn(2,16,7)
        changed=x.clone()
        changed[:,-1,0]+=100
        with torch.no_grad():
            self.assertFalse(torch.equal(model(x),model(changed)))

    def test_sampler_resume_reproduces_the_next_batch(self):
        active=np.arange(100,dtype=np.int64)
        sampler=BatchSampler(active,32,42)
        next(sampler); next(sampler)
        state=sampler.state_dict()
        expected=next(sampler)
        resumed=BatchSampler(active,32,42)
        resumed.load_state_dict(state)
        self.assertTrue(np.array_equal(expected,next(resumed)))


if __name__=="__main__":
    unittest.main()
