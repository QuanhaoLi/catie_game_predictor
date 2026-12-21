import unittest

from train_transformer.batch_policy import probe_candidates, select_microbatch


class BatchPolicyTests(unittest.TestCase):
    def test_oom_probe_starts_high_and_halves(self):
        self.assertEqual(list(probe_candidates(4096, 512)), [4096, 2048, 1024, 512])

    def test_cpu_keeps_the_requested_effective_batch(self):
        result = select_microbatch(None, "cpu", 1024, 65536, 128)
        self.assertEqual(result["microbatch"], 1024)
        self.assertEqual(result["accumulation_steps"], 1)


if __name__ == "__main__":
    unittest.main()
