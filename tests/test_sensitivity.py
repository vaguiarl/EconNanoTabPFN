import unittest
import torch
import numpy as np
from model import sample
from placebo import sampler, LABEL
from sensitivity import relative_prices

class Sensitivity(unittest.TestCase):
    def test_price_scale(self):
        x = np.random.default_rng(42).normal(size=(4,10,2))
        np.testing.assert_allclose(relative_prices(x+.25),relative_prices(x),atol=1e-14)
        np.testing.assert_array_equal(relative_prices(x)[...,1],0)

    def test_permutation_does_not_move_the_generator_stream(self):
        g1 = torch.Generator().manual_seed(10042)
        g2 = torch.Generator().manual_seed(10042)
        generate = sampler(42)
        for i in range(3):
            x,y = sample('qrum',32,50,g1)
            a,b = generate(LABEL,32,50,g2)
            self.assertTrue(torch.equal(x,a))
            self.assertTrue(torch.equal(y.sum(1),b.sum(1)))
            self.assertFalse(torch.equal(y,b))
            self.assertTrue(torch.equal(g1.get_state(),g2.get_state()))
