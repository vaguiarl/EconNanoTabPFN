"""Offline checks for the revised simulator. No training or real data required."""

import math
import unittest
from unittest.mock import patch

import torch

import adaptive as prior


class AdaptivePrior(unittest.TestCase):
    def test_matched_split_stream_and_whole_table_mixture(self):
        state = torch.get_rng_state()
        for seed in (42, 314, 2718):
            generate = prior.sampler(seed, 4)
            g = torch.Generator().manual_seed(seed + 10000)
            reference = torch.Generator().manual_seed(seed + 10000)
            lengths = torch.randint(10, 48, (4,), generator=torch.Generator().manual_seed(seed + 20000))
            for n in lengths.tolist():
                with patch.object(prior, "survey", wraps=prior.survey) as observe:
                    x, y = generate(prior.ARM, 32, 50, g)
                    observe.assert_called_once_with(16, 50, n, g)
                self.assertEqual(x.shape, (32, 50, 2))
                self.assertEqual(y.shape, (32, 50))
                self.assertTrue(torch.isfinite(x).all() and ((y == 0) | (y == 1)).all())
                left = prior.budgets(16, 50, reference)
                right = prior.survey(16, 50, n, reference)
                for actual, halves in zip((x, y), zip(left, right)):
                    self.assertTrue(torch.equal(actual, torch.cat(halves)))
                self.assertTrue(torch.equal(g.get_state(), reference.get_state()))
                intercepts = torch.exp(-x[:16])
                self.assertTrue((intercepts >= 10 - 1e-4).all() and (intercepts <= 100 + 1e-4).all())
                self.assertTrue((intercepts.amax(-1) >= 50 - 1e-4).all())
                grid = torch.tensor([-3., -1., 1., 3.]) / math.sqrt(5)
                blocks = x[16:, :48].reshape(16, 12, 4, 2).sort(dim=2).values
                torch.testing.assert_close(blocks, grid[None, None, :, None].expand_as(blocks))
                self.assertTrue(torch.isin(x[16:, 48:], grid).all())
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_budget_signs_against_marginal_utilities(self):
        # Two pairs with the same relative prices but different purchasing power.
        limits = torch.tensor([[50., 30.], [95., 57.], [30., 50.], [57., 95.]])
        gamma = torch.tensor([[2.], [0.5], [2.], [1.]])
        rho = 0.035
        uniforms = [
            torch.ones(4, 1, 1) * .75,  # lower bound 10
            ((limits - 10) / 90).expand(4, 4, 2),
            torch.tensor([[.2], [.5], [.6], [.9]]),
            .5 * (1 + gamma.log() / math.log(20)),
            torch.full((4, 1), math.log(100 * rho / .1) / math.log(80)),
            torch.full((4, 1), .9),  # disable persistent deviations
            torch.zeros(4, 1),
            torch.full((4, 4), .5),  # disable lapses
            torch.zeros(4, 4),
        ]
        normals = [torch.full((4, 1), 2.), torch.zeros(4, 1, 9), torch.zeros(4, 4)]
        with patch.object(torch, "rand", side_effect=uniforms), patch.object(torch, "randn", side_effect=normals):
            x, y = prior.budgets(4, 4, torch.Generator())
        torch.testing.assert_close(x, -limits.log().expand_as(x))
        # At half the budget, marginal utility per dollar equals
        # (B/p) u'(B/(2p)) up to the same positive factor for both goods.
        marginal = limits * (limits / 2).pow(-gamma[:, :, None])
        marginal[0, :, 0] *= math.exp((1 + gamma[0].item()) * .15 * 2)
        marginal[3] = limits * torch.exp(-rho * limits / 2)
        expected = (marginal[..., 0] > marginal[..., 1]).float()
        torch.testing.assert_close(y, expected)
        self.assertNotEqual(y[3, 0], y[3, 1])  # CARA responds to absolute price scale.

    def test_respondent_blocks_never_straddle_split(self):
        for n in range(10, 48):
            ids = prior.block_ids(50, n, 8)
            self.assertEqual(len(ids), 50)
            self.assertTrue(set(ids[:n].tolist()).isdisjoint(ids[n:].tolist()))
            for side in (ids[:n], ids[n:]):
                self.assertTrue(torch.equal(side - side[0], torch.arange(len(side)) // 8))

    def test_survey_random_effects_are_disjoint(self):
        # n=13 deliberately cuts the second respondent's block short.
        def simulate(support, query):
            effects = torch.tensor([[support, support, query, query]], dtype=torch.float32)
            with patch.object(torch, "randn", return_value=effects):
                return prior.survey(1, 24, 13, torch.Generator().manual_seed(811))

        x, y = simulate(100, -100)
        x_alt, y_alt = simulate(100, 100)
        x_other, y_other = simulate(-100, -100)
        torch.testing.assert_close(x, x_alt)
        torch.testing.assert_close(x, x_other)
        self.assertTrue((y[:, :13] == 0).all() and (y[:, 13:] == 1).all())
        self.assertTrue((y_alt == 0).all() and (y_other == 1).all())

    def test_survey_outside_probability_matches_three_way_logit(self):
        # Offset the table mean so that inside utility at zero fees sums
        # to one in exponentials. Both offers then move up the same fee grid.
        h, spread, beta = -3.8 + 2.25 * .5, 1.6, .018 * math.sqrt(20)
        offset = -h * math.sqrt(1 + 3 * spread**2 / math.pi**2)
        shocks = torch.full((1, 2), -offset / spread)
        ordering = torch.arange(4).expand(1, 2, 2, 4) / 4
        grid = torch.tensor([-3., -1., 1., 3.]) / math.sqrt(5)
        expected = 1 / (1 + .5 * torch.exp(-beta * grid) + .5 * torch.exp(-beta * grid))
        # A uniform draw just below or above each model probability
        # distinguishes the exact odds from an arbitrary monotone curve.
        thresholds = torch.cat((expected - 1e-4, expected + 1e-4))[None, :]
        uniforms = [ordering] + [torch.full((1, 1), .5)] * 4 + [thresholds]
        with patch.object(torch, "rand", side_effect=uniforms), patch.object(torch, "randn", return_value=shocks):
            x, y = prior.survey(1, 8, 4, torch.Generator())
        torch.testing.assert_close(x, grid.repeat(2)[None, :, None].expand_as(x))
        torch.testing.assert_close(y, torch.tensor([[1., 1., 1., 1., 0., 0., 0., 0.]]))
