import tempfile
import unittest
from pathlib import Path

import torch

from isobar.data import IDW, SIZE, Outages, fields, masks, simulate
from isobar.calibration import field_scores, split_padding, summary
from isobar.diffusion import Denoiser, RESIDUAL_SCALE, complete, diffusion_loss, schedule
from isobar.experiment import describe, generator, load


class OutageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_synthetic_fields_and_matched_outage_budget(self):
        reference = fields(3, generator(2))
        self.assertEqual(reference.shape, (3, 1, SIZE, SIZE))
        self.assertTrue(torch.equal(reference, fields(3, generator(2))))
        self.assertFalse(torch.equal(reference, fields(3, generator(3))))
        for regime in ("scattered", "block"):
            known = masks(3, regime, generator(7))
            self.assertTrue(torch.all((~known).flatten(1).sum(1) == SIZE * SIZE // 4))

    def test_baseline_ignores_missing_readings_and_anchors_visible_values(self):
        grid = torch.full((1, 1, SIZE, SIZE), 0.55)
        known = masks(1, "block", generator(5))
        grid[~known] = 983
        prediction = IDW()(grid, known)
        self.assertTrue(torch.equal(prediction[known], grid[known]))
        self.assertTrue(torch.allclose(prediction[~known], torch.full_like(prediction[~known], 0.55)))

    def test_cosine_schedule_is_strictly_decreasing(self):
        alpha_bars = schedule()
        self.assertTrue(torch.all((alpha_bars > 0) & (alpha_bars < 1)))
        self.assertTrue(torch.all(alpha_bars[1:] < alpha_bars[:-1]))

    def test_ddim_recovers_exact_residual_from_an_oracle_velocity(self):
        alpha_bars = schedule()
        known = masks(2, "block", generator(3))
        baseline = torch.full(known.shape, 0.4)
        residual = -0.5

        def oracle(state, _: torch.Tensor, observed, times):
            alpha = alpha_bars[times, None, None, None]
            return (alpha.sqrt() * state - torch.where(observed, 0, residual)) / (1 - alpha).sqrt()

        prediction = complete(oracle, baseline, known, draws=3, steps=7, rng=generator(8))
        expected = torch.where(known, baseline, baseline + RESIDUAL_SCALE * residual)
        self.assertTrue(torch.allclose(prediction, expected[:, None].expand_as(prediction), atol=1e-5))

    def test_separate_draws_and_exact_preservation_of_observations(self):
        known = masks(1, "scattered", generator(3))
        baseline = fields(1, generator(5))

        def zero_velocity(state, *_):
            return torch.zeros_like(state)

        result = complete(zero_velocity, baseline, known, draws=3, steps=4, rng=generator(7))
        again = complete(zero_velocity, baseline, known, draws=3, steps=4, rng=generator(7))
        self.assertTrue(torch.equal(result, again))
        self.assertFalse(torch.equal(result[:, 0], result[:, 1]))
        self.assertTrue(torch.equal(result[:, 0][known], baseline[known]))

    def test_empirical_scores_ignore_observed_cells(self):
        truth = torch.tensor([[[[0.0, 1.0]]]])
        known = torch.tensor([[[[True, False]]]])
        batch = Outages(truth, known, torch.zeros_like(truth))
        posterior = torch.tensor([[[[[0.0, 0.0]]], [[[0.0, 2.0]]]]])
        metric, _, _ = describe(batch, posterior)
        self.assertEqual(metric["idw_rmse"], 1.0)
        self.assertEqual(metric["diffusion_rmse"], 0.0)
        self.assertEqual(metric["diffusion_crps"], 0.5)
        self.assertEqual(metric["coverage_80"], 1.0)
        self.assertEqual(metric["max_observed_error"], 0.0)

    def test_training_gradient_and_checkpoint_round_trip(self):
        model = Denoiser()
        batch = simulate(4, "mixed", generator(31), IDW())
        loss = diffusion_loss(model, batch, generator(52), schedule())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(parameter.grad).all() for parameter in model.parameters()))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "weights.pt"
            torch.save({"stats": {"format": 1, "width": model.width}, "state_dict": model.state_dict()}, path)
            restored, stats = load(path)
            self.assertEqual(stats["format"], 1)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(model.parameters(), restored.parameters())))

    def test_field_calibration_uses_two_rank_thresholds_and_only_hidden_cells(self):
        truth = torch.tensor([[1.0, 3.0, 2.0, 6.0, 8.0, 90.0]])
        known = torch.tensor([[False, False, False, False, False, True]])
        lower, upper = -torch.ones_like(truth), torch.ones_like(truth)
        self.assertEqual(field_scores(truth, known, lower, upper).item(), 5.0)
        padding = split_padding(torch.tensor([0.0, 5.0, 3.0, 1.0]))
        self.assertEqual(padding, 5.0)
        self.assertEqual(summary(truth, known, lower, upper)["fields_covering_at_least_80"], 0)
        self.assertEqual(summary(truth, known, lower - padding, upper + padding)["fields_covering_at_least_80"], 1)
        with self.assertRaises(ValueError):
            split_padding(torch.tensor([1.0, 2.0, 3.0]))


if __name__ == "__main__":
    unittest.main()
