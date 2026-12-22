import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from contract import benchmark, block_ids, model_flops, validate_replay


class TrainingContract(unittest.TestCase):
    cfg = SimpleNamespace(hidden_size=4096, num_attention_heads=32, num_key_value_heads=8,
                          intermediate_size=12800, vocab_size=153376, num_hidden_layers=34,
                          rope_theta=16e6)

    def test_batches(self):
        batches = [i for step in range(3) for micro in range(4) for rank in range(8)
                   for i in block_ids(step, micro, rank, 137)]
        self.assertEqual(batches, [1 + i % 137 for i in range(192)])

    def test_timing(self):
        self.assertEqual(model_flops(self.cfg)['total'], 12539805560733696)
        report = benchmark(self.cfg, [122.] * 7 + [150.], [32] * 8)
        self.assertEqual(report['step_seconds'], 5.)
        self.assertAlmostEqual(report['mfu'], 12539805560733696 / 5 / 8 / 432e12)
        self.assertIsNone(benchmark(self.cfg, [150.] * 8, [-1] * 8)['mfu'])
        with self.assertRaises(ValueError):
            benchmark(self.cfg, [1.] * 7, [32] * 8)

    def test_replay(self):
        rows = [dict(step=i, blocks=[i], optimizer_step=i, loss=3.0, grad_l2=2., update_l2=.1)
                for i in range(1, 5)]
        validate_replay(rows, rows[2:])
        for change in (dict(step=2), dict(loss=3.04), dict(grad_l2=float('nan')), dict(blocks=[0])):
            with self.assertRaises(ValueError):
                validate_replay(rows, [dict(rows[2], **change), rows[3]])
