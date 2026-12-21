"""The pilot model shrinks width while preserving the full model by default."""
import unittest
import torch

from train_transformer.T_P_model.model import WDL

class ModelSizeTests(unittest.TestCase):
    def test_parameter_counts_and_output_shapes(self):
        for name,expected in (("full",151811),("pilot_40k",39043)):
            model=WDL(name)
            self.assertEqual(sum(p.numel() for p in model.parameters()),expected)
            output=model(torch.zeros(2,16,7))
            self.assertEqual(tuple(output.shape),(2,3))
            self.assertTrue(torch.isfinite(output).all())

if __name__=="__main__": unittest.main()
