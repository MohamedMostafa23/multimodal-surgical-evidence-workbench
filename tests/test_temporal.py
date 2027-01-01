import json
import math
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

if torch is not None:
    from scripts.temporal_control import run
    from surgical_workbench.temporal import TemporalTransformer, multi_positive_loss


@unittest.skipIf(torch is None, "Install the research environment for temporal model tests")
class TemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((Path(__file__).resolve().parents[1] /
                                 "configs/temporal-v2.json").read_bytes())
        threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)

    def test_initial_mean_and_trainable_positions(self):
        torch.manual_seed(17)
        model = TemporalTransformer(768, 4, **self.config["transformer"])
        frames = torch.nn.functional.normalize(torch.randn(5, 4, 768), dim=-1)
        torch.testing.assert_close(model(frames), torch.nn.functional.normalize(frames.mean(1)))
        with self.assertRaises(ValueError):
            model(frames[:, :1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        for _ in range(2):
            optimizer.zero_grad()
            model(frames)[:, 0].sum().backward()
            optimizer.step()
        self.assertGreater(model.position.grad.norm().item(), 0)
        model.eval()
        torch.testing.assert_close(model(frames).norm(dim=1), torch.ones(5))

    def test_equal_action_weight_and_full_denominator(self):
        scores = torch.tensor([[2., 1., 1.], [1., 2., 3.]]).log().requires_grad_()
        mask = torch.tensor([[True, True, False], [False, True, False]])
        loss = multi_positive_loss(scores, mask, 1)
        expected = ((math.log(2) + math.log(4)) / 2 + math.log(3)) / 2
        self.assertAlmostEqual(loss.item(), expected, places=6)
        loss.backward()
        self.assertTrue((scores.grad[:, 2] > 0).all())

    def test_invalid_supervision(self):
        scores = torch.ones(2, 3)
        mask = torch.ones_like(scores, dtype=torch.bool)
        for invalid, temp in [(mask[:, :2], 1), (scores, 1), (~mask, 1), (mask, 0), (mask, math.nan)]:
            with self.assertRaises(ValueError):
                multi_positive_loss(scores, invalid, temp)

    def test_direction_control(self):
        result = run(self.config, 17)
        self.assertLessEqual(result["max_mean_difference"], 1e-6)
        self.assertGreaterEqual(result["both_correct"], 60)
