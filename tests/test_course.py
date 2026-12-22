"""Small CPU parity checks, independent of network access and notebook files.

Reference: Prior Labs course.ipynb, SHA-256
ce5a7581695c00c77c4fa5f6d749d4b1246b5d7a1890689cc95ac0dc670a4f36.
The numeric fixture below was measured on cells 13–14 with PyTorch 2.10,
initializing directly at seed 42, without consuming the example plot's RNG.
"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

from model import Nano, sample
import train


class CourseParity(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_initialization_and_reference_prediction(self):
        torch.manual_seed(42)
        net = Nano()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 85538)

        # Replay just the initialization order with stock PyTorch primitives.
        torch.manual_seed(42)
        modules = [nn.Linear(1, 48), nn.Linear(1, 48)]
        for _ in range(2):
            modules.extend(nn.MultiheadAttention(48, 4, batch_first=True) for _ in range(2))
            modules.extend([nn.Linear(48, 192), nn.Linear(192, 48)])
            modules.extend(nn.LayerNorm(48) for _ in range(3))
        modules.extend([nn.Linear(48, 192), nn.Linear(192, 2)])
        expected = nn.ModuleList(modules)
        for actual, reference in zip(net.parameters(), expected.parameters(), strict=True):
            torch.testing.assert_close(actual, reference, atol=0, rtol=0)

        # A deterministic design avoids dependence on the platform's normal sampler.
        v = torch.arange(26).reshape(1, 13, 2)
        x = ((v.square() + 3*v + 5) % 23).double() / 7
        y = torch.tensor([[1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0]])
        logits = net.double()(x[:, :10], y[:, :10].double(), x[:, 10:])[0]
        reference = logits.new_tensor([
            [0.1529444312, 0.0424608356],
            [0.1492283606, 0.0381646173],
            [0.2798735297, 0.1378063367],
        ])
        torch.testing.assert_close(logits, reference, atol=2e-6, rtol=1e-5)

        loss = F.cross_entropy(logits, y[0, 10:])
        grads = torch.autograd.grad(loss, tuple(net.parameters()))
        # One independent reference norm for each of the 44 parameter gradients.
        norms = logits.new_tensor([
            .0475496098, .0329386175, .0204214665, .1011360144,
            .3019246987, .0641327504, .3591502115, .1041041745,
            .1884921135, .0357267439, .2443060029, .0581620266,
            .1254971047, .0188244477, .2608360192, .0595654558,
            .0548241276, .0648881197, .0474217503, .0618723366,
            .0476226553, .0598188126, .1698889921, .0273692946,
            .2475240494, .0554471279, .1670928197, .0313960731,
            .2019465045, .0503716318, .1465983010, .0200182974,
            .2667916306, .0537515012, .0448102067, .0567495650,
            .0508907348, .0522703296, .0538646204, .0531984645,
            .7109854730, .0959553528, 1.5257986166, .2784998739,
        ])
        torch.testing.assert_close(torch.stack([g.norm() for g in grads]), norms,
                                   atol=2e-6, rtol=1e-5)

    def test_course_line_draw(self):
        # Cell 9. The context draw is deliberately external to the data RNG.
        g = torch.Generator().manual_seed(10042)
        x, y = sample("lines", 32, 50, g)
        torch.manual_seed(10042)
        intercept, slope = (torch.randn(32, 1) for _ in range(2))
        first, distance, noise = (torch.randn(32, 50) for _ in range(3))
        line = intercept + slope*first
        second = line + distance
        self.assertTrue(torch.equal(x, torch.stack([first, second], -1)))
        self.assertTrue(torch.equal(y, (second + noise*.1 > line).float()))
        self.assertTrue(torch.equal(g.get_state(), torch.get_rng_state()))

    def test_training_uses_independent_split_stream(self):
        lengths = torch.randint(10, 48, (3,), generator=torch.Generator().manual_seed(20042))
        data_rng = torch.Generator().manual_seed(10042)
        observed = []

        def check_batch(module, args):
            context, labels, query = args
            n = context.shape[1]
            observed.append(n)
            x, y = sample("lines", 32, 50, data_rng)
            self.assertTrue(torch.equal(torch.cat([context, query], dim=1), x))
            self.assertTrue(torch.equal(labels, y[:, :n]))

        torch.manual_seed(42)
        net = Nano()
        self.addCleanup(net.register_forward_pre_hook(check_batch).remove)
        with tempfile.TemporaryDirectory() as out, patch.object(train, "Nano", return_value=net):
            train.train("lines", 42, len(lengths), "cpu", Path(out))
        self.assertEqual(observed, lengths.tolist())
