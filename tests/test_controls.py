"""Regression tests for fixed support and query splits, scoring and inference."""

import math
import unittest

import numpy as np
import torch

from controls import metrics, predict, tasks
from model import Nano


class ControlTests(unittest.TestCase):
    def test_fixed_splits(self):
        sets = list(tasks())
        self.assertEqual([name for _, name, _ in sets], [
            "line", "sine wave", "sine + fast wave", "breast_cancer", "wine_0_1", "digits_3_8"])
        for i, ((_, name, arrays), (_, _, repeat)) in enumerate(zip(sets, tasks())):
            x, q, y, truth = arrays
            with self.subTest(name=name):
                self.assertEqual(x.shape, (40, 2))
                self.assertEqual(q.shape, ((200, 200, 200, 529, 90, 317)[i], 2))
                self.assertEqual(y.sum(), (20, 24, 21, 25, 22, 19)[i])
                self.assertEqual(truth.sum(), (102, 117, 107, 332, 49, 155)[i])
                for a, b in zip(arrays, repeat):
                    np.testing.assert_array_equal(a, b)
                if i < 3:
                    self.assertAlmostEqual(x.sum(), (4.205610911, 32.308281905, -38.897040651)[i])

    def test_scoring(self):
        nll, acc = metrics([0, 1], [.5, .5])
        self.assertAlmostEqual(nll, math.log(2))
        self.assertEqual(acc, .5)
        self.assertAlmostEqual(metrics([1], [0])[0], -math.log(1e-7))
        for invalid in [[np.nan], [1.1], [-.2], [], [.8, .2]]:
            with self.assertRaises(ValueError):
                metrics([1], invalid)

    def test_query_batch_isolation(self):
        _, _, (x, q, y, _) = next(tasks())
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            net = Nano().eval()
        p = predict(net, x, y, q[:10])
        self.assertEqual(p.shape, (10,))
        self.assertTrue(np.all((0 <= p) & (p <= 1)))
        np.testing.assert_allclose(p[:1], predict(net, x, y, q[:1]), atol=1e-6)
