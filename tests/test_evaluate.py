"""Offline cross-checks for the real-data evaluation, using artificial panels."""
import unittest

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch

import evaluate as ev
from model import Nano, ces_log_odds, neither, sample


class Evaluation(unittest.TestCase):
    def test_batched_logistic_matches_independent_fits(self):
        rng = np.random.default_rng(71)
        for n in (5, 10, 16, 45):
            with self.subTest(n=n):
                x = rng.normal(size=(7, n, 2)) * [0.3, 3.0] + [8., -4.]
                q = rng.normal(size=(7, 11, 2)) * [0.3, 3.0] + [8., -4.]
                y = rng.integers(0, 2, (7, n))
                y[:, :2] = [0, 1]
                y[0], y[1] = 0, 1
                x[2, :, 0] = 8.  # Constant feature.
                x[3, :, 1] = x[3, :, 0]  # Collinearity.
                y[4] = x[4, :, 0] > np.median(x[4, :, 0])  # Separation.
                actual = ev.logistic(x, y, q)
                self.assertEqual(actual.shape, (7, 11))
                np.testing.assert_allclose(actual[0], .5 / (n+1))
                np.testing.assert_allclose(actual[1], (n+.5) / (n+1))
                for k in range(2, len(x)):
                    scaler = StandardScaler().fit(x[k])
                    model = LogisticRegression(C=1., solver="lbfgs", tol=1e-12, max_iter=1000)
                    model.fit(scaler.transform(x[k]), y[k])
                    ref = model.predict_proba(scaler.transform(q[k]))[:, 1]
                    np.testing.assert_allclose(actual[k], ref, rtol=1e-6, atol=1e-7)

    def test_survey_folds_and_price_lookup(self):
        people = 17  # Unequal fold sizes expose weighting and offset mistakes.
        folds = list(ev.survey_folds(people))
        self.assertEqual(len(folds), 25)
        np.testing.assert_array_equal(np.sort(np.concatenate([f for _, f in folds[::5]])),
                                      np.arange(people))
        for i, (support, heldout) in enumerate(folds):
            self.assertEqual(len(set(support)), 5)
            np.testing.assert_array_equal(heldout, folds[5*(i//5)][1])
            self.assertFalse(set(support) & set(heldout))

        for name, tasks in (("norway", 8), ("chorus", 9)):
            grid = np.array(ev.GRIDS[name])
            ids, rows = np.arange(people)[:, None], np.arange(tasks)[None, :]
            prices = np.stack([grid[(ids+rows) % 4], grid[(ids+2*rows+1) % 4]], axis=-1)
            labels = (ids >> rows) & 1  # Each history uniquely identifies a person.
            for size in (2, 5):
                with self.subTest(name=name, size=size):
                    x, y, q, truth, lookup = ev.build(name, list(zip(prices, labels)), size)
                    self.assertEqual(x.shape, (25, tasks*size, 2))
                    self.assertEqual(q.shape, (25, 16, 2))
                    self.assertEqual(truth.shape, (5*people, tasks))
                    for i, (support, _) in enumerate(folds):
                        np.testing.assert_array_equal(x[i], prices[support[:size]].reshape(-1, 2))
                        np.testing.assert_array_equal(y[i], labels[support[:size]].ravel())
                    test_ids = np.concatenate([test for _, test in folds])
                    np.testing.assert_array_equal(truth, labels[test_ids])
                    np.testing.assert_array_equal(q.reshape(-1, 2)[lookup], prices[test_ids])
                    # Same fee pair in different tables must use its own context.
                    table_ids = np.repeat(np.arange(25)[:, None], 16, axis=1)
                    outputs, _ = ev.diagnostics(table_ids, lookup)
                    expected = np.concatenate([np.full((len(test), tasks), i)
                                               for i, (_, test) in enumerate(folds)])
                    np.testing.assert_array_equal(outputs, expected)

    def test_budget_queries_stay_fixed(self):
        x = np.arange(3*21*2).reshape(3, 21, 2)
        y = (x[..., 0] % 5 > 2).astype(int)
        for size in (5, 10, 15):
            support, labels, q, target, lookup = ev.build("choi", list(zip(x, y)), size)
            np.testing.assert_array_equal(support, x[:, :size])
            np.testing.assert_array_equal(labels, y[:, :size])
            np.testing.assert_array_equal(q[:, :6], x[:, 15:])
            np.testing.assert_array_equal(q[:, 6:], x[:, 15:] + .25)
            np.testing.assert_array_equal(target, y[:, 15:])
            self.assertIsNone(lookup)

    def test_shape_diagnostics(self):
        p, diag = ev.diagnostics(np.array([[.1, .7, .4, .6]]), None)
        np.testing.assert_allclose(p, [[.1, .7]])
        self.assertAlmostEqual(diag["scale_drift"], .2)
        # An isolated interior spike has two decreasing edges and two
        # negative mixed differences. The second table is a valid CDF.
        spike = np.zeros((4, 4))
        spike[1, 1] = .25
        cdf = np.outer(np.arange(1, 5), np.arange(1, 5)) / 16
        raw = np.stack([spike, cdf]).reshape(2, 16)
        p, diag = ev.diagnostics(raw, np.array([[5, 31, 16]]))
        np.testing.assert_allclose(p, [[.25, 1., 1/16]])
        self.assertAlmostEqual(diag["decrease_rate"], 2/48)
        self.assertAlmostEqual(diag["rectangle_rate"], 2/18)
        self.assertAlmostEqual(diag["negative_mass"], .25)

    def test_scores_clipping_ties_and_bin_aggregation(self):
        p = np.array([[0., 1., .51], [.5, .15, .19]])
        y = np.array([[1, 1, 1], [0, 0, 1]])
        scores = ev.metrics(p, y)
        self.assertAlmostEqual(scores["nll"], -np.log([1e-7, 1-1e-7, .51, .5, .85, .19]).mean())
        self.assertAlmostEqual(scores["brier"], (1 + .49**2 + .5**2 + .15**2 + .81**2)/6)
        self.assertAlmostEqual(scores["accuracy"], 4/6)
        self.assertAlmostEqual(scores["mean_prob"], 2.35/6)
        self.assertAlmostEqual(scores["event_rate"], 4/6)
        self.assertAlmostEqual(scores["ece10"], (1 + .01 + .66)/6)

    def test_queries_are_independent_of_other_queries_and_tables(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(49, 10, 2))  # Cross the 48-table inference boundary.
        y = rng.integers(0, 2, size=(49, 10))
        q = rng.normal(size=(49, 3, 2))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            net = Nano().eval()
        p = ev.predict(net, x, y, q)
        alone = ev.predict(net, x[-1:], y[-1:], q[-1:, 1:2])
        np.testing.assert_allclose(p[-1, 1], alone.item(), atol=1e-6)
        q[:, [0, 2]] *= 1e4
        np.testing.assert_allclose(ev.predict(net, x, y, q)[:, 1], p[:, 1], atol=1e-6)

    def test_economic_prior_constraints_and_whole_table_mixture(self):
        g = torch.Generator().manual_seed(10)
        mix_x, mix_y = sample("mix", 32, 50, g)
        g.manual_seed(10)
        left, right = [sample(arm, 16, 50, g) for arm in ("ces", "qrum")]
        torch.testing.assert_close(mix_x, torch.cat([left[0], right[0]]))
        torch.testing.assert_close(mix_y, torch.cat([left[1], right[1]]))
        prices = torch.log(torch.tensor([[2., 4.], [6., 12.]]))
        expected = torch.tensor([18., 18.])  # (3/1)^2 * (1/2)^(-1)
        torch.testing.assert_close(ces_log_odds(prices, 2., np.log(3.)).exp(), expected)
        fees = torch.tensor([[1., 2.], [1., 1.], [0., 3.], [2., 3.]])
        torch.testing.assert_close(neither(fees, torch.tensor([1., 2.])),
                                   torch.tensor([1., 0., 0., 1.]))
