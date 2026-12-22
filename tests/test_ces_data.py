"""Set CES_DATA_ROOT for the optional source and ordering checks."""

from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import ces_data as ces


class TestCESData(unittest.TestCase):
    def test_price_only_features_and_exact_ties(self):
        # The reciprocal of a float32 price need not recover the exact intercept.
        prices = np.array([1 / 96.2, 1 / 61.4], dtype=np.float32)
        limits = np.tile(1.0 / prices.astype(float), (1, 12, 1))
        q = np.tile([[48.1, 30.7], [96.2, 0], [0, 61.4]], (1, 4, 1))
        [(x, y)] = ces._panels(limits, q.astype(np.float32).astype(float))
        np.testing.assert_array_equal(y, [0, 1, 0] * 4)
        np.testing.assert_allclose(np.exp(x), np.tile([1 / 96.2, 1 / 61.4], (12, 1)))
        [(x_other, y_other)] = ces._panels(limits, np.roll(q, 1, axis=1))
        np.testing.assert_array_equal(x, x_other)
        self.assertFalse(np.array_equal(y, y_other))

    def test_rejects_incomplete_or_malformed_panel(self):
        limits = np.ones((1, 12, 2))
        with self.assertRaises(ValueError):
            ces._panels(limits[:, :11], limits[:, :11])
        for value in (0, -1, np.nan, 1.04):
            bad = limits.copy()
            bad[0, 0, 0] = value
            with self.assertRaises(ValueError):
                ces._panels(bad, limits)

    def test_source_integrity_before_stata_parsing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ces._HASHES:
                (Path(tmp) / name).write_bytes(b"unexpected")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    ces._read(Path(tmp), name, [])

    def test_original_files_must_be_in_the_named_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "other").mkdir()
            for name in ces._HASHES:
                (root / "other" / name).write_bytes(b"wrong location")
                with self.assertRaisesRegex(FileNotFoundError, "CES_DATA.md"):
                    ces._read(root, name, [])

    def test_zip_member_integrity_and_direct_file_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / ces._ARCHIVE
            with ZipFile(path, "w") as archive:
                archive.writestr("other/" + ces._DN, b"nested")
            with self.assertRaisesRegex(ValueError, "at the root"):
                ces._read(root, ces._DN, [])
            with ZipFile(path, "w") as archive:
                archive.writestr(ces._DN, b"original")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                ces._read(root, ces._DN, [])
            with (patch.dict(ces._HASHES, {ces._DN: sha256(b"original").hexdigest()}),
                  patch.object(ces.pd, "read_stata") as parse):
                ces._read(root, ces._DN, ["id"])
                self.assertEqual(parse.call_args.args[0].read(), b"original")
                (root / ces._DN).write_bytes(b"modified")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    ces._read(root, ces._DN, [])
                parse.assert_called_once()

    @unittest.skipUnless(os.getenv("CES_DATA_ROOT"), "Set CES_DATA_ROOT to check real panels")
    def test_source_panels(self):
        data = ces.load(Path(os.environ["CES_DATA_ROOT"]))
        self.assertEqual(list(data), ["choi2014", "drichoutis2020"])
        for name, n, rounds, positives, digest in (
            ("choi2014", 1182, 25, 14882,
             "1495f3253f9523d979148130a2f66c0d3cb5975b29505116893afb808ef38208"),
            ("drichoutis2020", 343, 60, 11261,
             "af7555609ec3e87614c483d664e9f78167c71a27662be832229727275e9c9e88"),
        ):
            with self.subTest(name=name):
                x, y = map(np.stack, zip(*data[name]))
                self.assertEqual(x.shape, (n, rounds, 2))
                self.assertEqual(y.shape, (n, rounds))
                self.assertTrue(np.isfinite(x).all())
                self.assertTrue(np.isin(y, [0, 1]).all())
                self.assertEqual(y.sum(), positives)
                # Integer serialization fixes subject, good and round order across libm versions.
                ticks = np.rint(10 * np.exp(-x)).astype("<i4")
                self.assertEqual(sha256(ticks.tobytes() + y.astype("u1").tobytes()).hexdigest(), digest)
