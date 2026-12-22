"""Run with QR_DATA_ROOT set to include the pinned public-source checks."""

from collections import Counter
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import qr_data as qr


class TestQRData(unittest.TestCase):
    def test_integrity_check_precedes_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in (qr.NORWAY, qr.CHORUS):
                path = root / name
                path.write_bytes(b"wrong version")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    qr._read(root, name)

    def test_only_original_files_in_the_named_directory_are_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "other").mkdir()
            for name in (qr.NORWAY, qr.CHORUS):
                with self.subTest(name=name), patch.dict(qr.SHA256, {name: sha256(b"v1").hexdigest()}):
                    (root / "other" / name).write_bytes(b"v1")
                    with self.assertRaisesRegex(FileNotFoundError, "QR_DATA.md"):
                        qr._read(root, name)
                    (root / name).write_bytes(b"v1")
                    self.assertEqual(qr._read(root, name), b"v1")
                    (root / name).write_bytes(b"v2")
                    with self.assertRaisesRegex(ValueError, "SHA-256"):
                        qr._read(root, name)

    def test_ambiguous_or_incomplete_design(self):
        a, b = ("A",) * 6, ("B",) * 6
        self.assertEqual(qr._mode(Counter({a: 65, b: 8})), a)
        for votes in (Counter(), Counter({a: 65, b: 65}), Counter({("",) * 6: 65})):
            with self.assertRaises(ValueError):
                qr._mode(votes)

    def test_opt_out_encoding(self):
        [(x, y)] = qr._pack([300, 0, 0, 200, 100, 100],
                             [1, 0, 0, 0, 1, 0, 0, 0, 1], 1, 3, (1, 1, 1))
        np.testing.assert_array_equal(x, [[300, 0], [0, 200], [100, 100]])
        np.testing.assert_array_equal(y, [0, 0, 1])
        with self.assertRaisesRegex(ValueError, "one binary choice"):
            qr._pack([100, 300], [0, 1, 1], 1, 1, (0, 1, 1))

    @unittest.skipUnless(os.getenv("QR_DATA_ROOT"), "Set QR_DATA_ROOT for the two public files")
    def test_complete_sources(self):
        root = Path(os.environ["QR_DATA_ROOT"])
        data, again = qr.load(root), qr.load(root)
        self.assertEqual(list(data), ["norway", "chorus"])
        for name, people, tasks, positives, pairs, always_in, always_out, digest in (
                ("norway", 1091, 8, 959, 12, 763, 37,
                 "5628b215e8eec526047c016a137add6bfeeee3308921c42f046530244bc2a77f"),
                ("chorus", 288, 9, 95, 7, 237, 0,
                 "6208433a5d1f3c14ea6082076453e6ca63d3d119198825acfd92373af6a4a138")):
            with self.subTest(name=name):
                x, y = map(np.stack, zip(*data[name]))
                x2, y2 = map(np.stack, zip(*again[name]))
                np.testing.assert_array_equal(x, x2)
                np.testing.assert_array_equal(y, y2)
                # Pin every price pair and label in respondent and menu order.
                payload = x.astype("<i4").tobytes() + y.astype("u1").tobytes()
                self.assertEqual(sha256(payload).hexdigest(), digest)
                self.assertEqual(x.shape, (people, tasks, 2))
                self.assertEqual(y.shape, (people, tasks))
                self.assertTrue((np.ptp(x, axis=1) > 0).all())
                self.assertEqual(len(np.unique(x.reshape(-1, 2), axis=0)), pairs)
                self.assertEqual(y.sum(), positives)
                self.assertEqual((y.sum(axis=1) == 0).sum(), always_in)
                self.assertEqual((y.sum(axis=1) == tasks).sum(), always_out)
